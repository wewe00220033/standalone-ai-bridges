import io
import json
import urllib.request
from unittest.mock import Mock

import pytest

import doko_image_loop as dil


def test_judge_cli_defaults():
    args = dil.build_arg_parser().parse_args(['--input', 'example.txt'])
    assert (args.judge_provider, args.judge_every, args.judge_min_score, args.judge_max_retries) == ('none', 1, 8.5, 2)


@pytest.mark.parametrize('provider', ['shelby', 'doko', 'kimi'])
def test_cli_forwards_judge_options(tmp_path, monkeypatch, provider):
    src = tmp_path / 'example.txt'
    src.write_text('Draw a quiet landscape with a mountain and trees.', encoding='utf-8')
    run = Mock(return_value={'ok': True, 'status': 'completed', 'completed': 1, 'failed': 0, 'items': []})
    monkeypatch.setattr(dil, 'run_file_loop', run)
    monkeypatch.setattr(dil, 'discover_input_files', lambda *a, **kw: [src])
    monkeypatch.setattr(dil, 'extract_prompts_from_file', lambda *a, **kw: [])
    dil.main(['--input', str(src), '--output-dir', str(tmp_path / 'out'), '--judge-provider', provider, '--judge-every', '2', '--judge-min-score', '9.25', '--judge-max-retries', '4'])
    run.assert_called_once()
    kwargs = run.call_args.kwargs
    assert kwargs['judge_provider'] == provider
    assert kwargs['judge_every'] == 2
    assert kwargs['judge_min_score'] == 9.25
    assert kwargs['judge_max_retries'] == 4


@pytest.fixture
def exercise_loop(tmp_path, monkeypatch):
    src = tmp_path / 'prompts.txt'
    src.write_text('A landscape with trees and a river.', encoding='utf-8')
    monkeypatch.setattr(dil, '_load_doko_module', lambda: Mock())
    monkeypatch.setattr(dil, '_append_jsonl', lambda *a, **kw: None)
    monkeypatch.setattr(dil.time, 'sleep', lambda *a: None)
    monkeypatch.setattr(urllib.request, 'urlopen', lambda *a, **kw: pytest.fail('Unexpected network request'))

    def run(scores, count=1, provider='shelby', every=1, retries=2, threshold=8.5):
        prompts = [{'index': i, 'title': f'Scene {i}', 'prompt': f'Draw landscape number {i} with trees and a river.'} for i in range(1, count + 1)]
        monkeypatch.setattr(dil, 'extract_prompts_and_directives', lambda *a, **kw: (prompts, {}))
        generated = []
        judged = []
        values = iter(scores)

        def generate(module, prompt, output, **kwargs):
            generated.append(str(output))
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_bytes(b'mocked-image')
            return {'success': True, 'bytes_count': 12, 'width': 512, 'height': 512, 'format': 'PNG', 'model': kwargs.get('model'), 'attempt': 1}

        def evaluate(image_path, **kwargs):
            judged.append(str(image_path))
            assert kwargs['judge_provider'] == provider
            assert kwargs['min_score'] == threshold
            score = next(values)
            return {'provider': provider, 'score': score, 'passed': None if score is None else score >= threshold, 'notes': 'mock verdict', 'error': 'timeout' if score is None else None}

        monkeypatch.setattr(dil, '_call_duck_image_gen', generate)
        monkeypatch.setattr(dil, '_evaluate_image_with_judge', evaluate)
        result = dil.run_file_loop(src, tmp_path / 'out', ref_strategy='none', first_image_gate='off', continuity='off', min_delay=0, max_delay=0, explicit_delay=True, resume=False, confirmed=True, judge_provider=provider, judge_every=every, judge_min_score=threshold, judge_max_retries=retries)
        return result, generated, judged
    return run


def test_none_disables_judge(exercise_loop):
    result, generated, judged = exercise_loop([], count=2, provider='none')
    assert len(generated) == 2
    assert judged == []
    assert all('judge' not in rec for rec in result['items'])


def test_judge_every_two(exercise_loop):
    result, generated, judged = exercise_loop([9.0, 9.5], count=4, every=2)
    assert len(generated) == 4
    assert judged == [generated[1], generated[3]]
    assert ['judge' in rec for rec in result['items']] == [False, True, False, True]


def test_retry_then_boundary_acceptance(exercise_loop):
    result, generated, judged = exercise_loop([8.49, 8.5])
    assert len(generated) == len(judged) == 2
    assert generated[0] == generated[1]
    assert result['items'][0]['judge'] == {'provider': 'shelby', 'score': 8.5, 'passed': True, 'attempts': 2, 'notes': 'mock verdict', 'error': None}


@pytest.mark.parametrize('retries', [0, 1, 2])
def test_retry_limit(exercise_loop, retries):
    result, generated, judged = exercise_loop([5.0] * (retries + 1), retries=retries)
    assert len(generated) == len(judged) == retries + 1
    verdict = result['items'][0]['judge']
    assert verdict['attempts'] == retries + 1
    assert verdict['passed'] is False


def test_fail_soft_continues_loop(exercise_loop):
    result, generated, judged = exercise_loop([None, 9.0], count=2)
    assert len(generated) == len(judged) == 2
    assert result['items'][0]['judge']['passed'] is None
    assert result['items'][0]['judge']['error'] == 'timeout'
    assert result['items'][1]['judge']['passed'] is True


def test_network_timeout_is_fail_soft(tmp_path, monkeypatch):
    image = tmp_path / 'image.png'
    image.write_bytes(b'fixture')
    request = Mock(side_effect=TimeoutError('network timeout'))
    monkeypatch.setattr(urllib.request, 'urlopen', request)
    verdict = dil._evaluate_image_with_judge(image)
    request.assert_called_once()
    assert verdict['score'] is None
    assert verdict['passed'] is None
    assert verdict['error'] == 'network timeout'


@pytest.mark.parametrize('content, expected', [('Score: 8.75/10', 8.75), ('{"score": 9, "notes": "good"}', 9.0), ('7.5 out of 10', 7.5)])
def test_response_parsing_and_reference(tmp_path, monkeypatch, content, expected):
    image = tmp_path / 'generated.png'
    reference = tmp_path / 'reference.png'
    image.write_bytes(b'generated')
    reference.write_bytes(b'reference')
    monkeypatch.setenv('SHELBY_JUDGE_URL', 'http://127.0.0.1:8026/test')

    def respond(request, timeout):
        assert request.full_url == 'http://127.0.0.1:8026/test'
        assert timeout == 90
        payload = json.loads(request.data)
        parts = payload['messages'][0]['content']
        images = [part for part in parts if part['type'] == 'image_url']
        assert len(images) == 2
        assert all(part['image_url']['url'].startswith('data:image/png;base64,') for part in images)
        return io.BytesIO(json.dumps({'choices': [{'message': {'content': content}}]}).encode())

    monkeypatch.setattr(urllib.request, 'urlopen', respond)
    verdict = dil._evaluate_image_with_judge(image, ref_image=reference)
    assert verdict['error'] is None
    assert verdict['score'] == expected
    assert verdict['passed'] is (expected >= 8.5)
