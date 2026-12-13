"""Run the manuscript labelers and native Gemma tools in-process on local GPUs."""

import argparse
from collections import Counter
from contextlib import closing, nullcontext
from hashlib import file_digest, sha256
from itertools import islice
import json
from pathlib import Path
import re
import shutil
import sqlite3
from tempfile import TemporaryDirectory

from prepare import ROOT, SCALARS
from task_labeling.pipeline import icd
from task_labeling.pipeline.icd_contract import SCHEMA, TOOL
from zero_shot.pipeline.common import sha


REVISION = '842da3794eaa0b77d5f08bae87a17459d91ff475'
INDEX_DIGEST = '3664416225f56303c651e1899b931c99209284743e811cc2fdb8b615edf030ed'
LIMIT = 32768
PROMPT_PATH = ROOT / 'task_labeling/prompts'


def messages(prompt, text):
    return [{'role': 'system', 'content': prompt}, {'role': 'user', 'content': text}]


def scalar_value(task, answer):
    if task == 'pod':
        return int(answer) if re.fullmatch(r'-1|\d+', answer) else None
    allowed = {'0', '1'} if task in ('mortality', 'surgery') else {'-1', '0', '1'}
    return int(answer) if answer in allowed else None


def gemma_history(history):
    # The manuscript wrapper uses the OpenAI string representation. The pinned
    # Gemma template renders tool parameters from an object instead.
    rendered = []
    for message in history:
        calls = message.get('tool_calls')
        if calls:
            message = dict(message, tool_calls=[dict(call, function=dict(call['function'],
                           arguments=json.loads(call['function']['arguments']))) for call in calls])
        rendered.append(message)
    return rendered


class Engine:
    def __init__(self, gpus, model):
        from transformers import AutoTokenizer
        from vllm import LLM, SamplingParams
        try:
            from vllm.reasoning.gemma4_utils import parse_thinking_output
            from vllm.tool_parsers.gemma4_utils import parse_tool_calls
        except ImportError:
            from transformers.models.gemma4.utils_gemma4 import parse_thinking_output, parse_tool_calls

        self.tokenizer = AutoTokenizer.from_pretrained(model, local_files_only=True)
        self.sampling = SamplingParams
        self.parse_thinking = parse_thinking_output
        self.parse_tools = parse_tool_calls
        self.tool_response_id = self.tokenizer.convert_tokens_to_ids('<|tool_response>')
        self.llm = LLM(model=str(model), dtype='bfloat16', tensor_parallel_size=gpus,
                       language_model_only=True, max_model_len=LIMIT, gpu_memory_utilization=0.92,
                       max_num_seqs=64, enable_prefix_caching=True, disable_log_stats=True,
                       safetensors_load_strategy='prefetch', distributed_executor_backend='mp')

    def generate(self, histories, seeds, caps, with_tools=False):
        prompts, params, positions = [], [], []
        outputs = [dict(status='context_limit', content='', thinking=False, tool_calls=[])
                   for _ in histories]
        tools = [TOOL] if with_tools else None
        for position, (history, seed, cap) in enumerate(zip(histories, seeds, caps, strict=True)):
            ids = self.tokenizer.apply_chat_template(gemma_history(history) if with_tools else history,
                                                     tools=tools, enable_thinking=True,
                                                     tokenize=True, return_dict=False,
                                                     add_generation_prompt=True)
            if len(ids) + cap > LIMIT:
                continue
            prompts.append({'prompt_token_ids': ids})
            stops = [self.tool_response_id] if with_tools else None
            params.append(self.sampling(max_tokens=cap, temperature=1.0, top_p=0.95, seed=seed,
                                        stop_token_ids=stops, skip_special_tokens=False,
                                        detokenize=False))
            positions.append(position)
        if not prompts:
            return outputs
        generated = self.llm.generate(prompts, params, use_tqdm=False)
        for index, result in zip(positions, generated, strict=True):
            choice = result.outputs[0]
            raw = self.tokenizer.decode(choice.token_ids, skip_special_tokens=False)
            parsed = self.parse_thinking(raw)
            content = (parsed['answer'] or '').removesuffix('<|tool_response>').strip()
            content = re.sub(r'^(?:final|model)\s*\n', '', content).strip()
            calls = []
            if with_tools and choice.finish_reason == 'stop':
                try:
                    calls = self.parse_tools(raw)
                except (ValueError, TypeError):
                    pass
            outputs[index] = dict(status=choice.finish_reason, content=content,
                                  thinking=bool(parsed['thinking']) or '<|channel>thought' in raw,
                                  reasoning=parsed['thinking'] if calls else None,
                                  tool_calls=calls, output_tokens=len(choice.token_ids))
        return outputs


def seed_for(key, attempt, phase=''):
    return int.from_bytes(sha256(f'54|{key}|{attempt}|{phase}'.encode()).digest()[:4], 'big')


def batches(items, size):
    for start in range(0, len(items), size):
        yield items[start:start + size]


def save(db, stage, key, result):
    db.execute('insert into result values (?,?,?)', (stage, key, json.dumps(result)))


def run_scalars(engine, db, cases, size):
    prompts = {t: (PROMPT_PATH / f'{t}.txt').read_text(encoding='utf-8') for t in (*SCALARS, 'pod')}
    known = {r[0] for r in db.execute("select key from result where stage='scalar'")}
    work = []
    for row in cases:
        tasks = list(SCALARS) if row['main'] else []
        if row['pod']:
            tasks.append('pod')
        for task in tasks:
            key = row['id'] + ':' + task
            if key not in known:
                note = row['surgery_text'] if task == 'surgery' else row['text']
                work.append((key, task, messages(prompts[task], note)))
    print(f'scalar remaining {len(work)}', flush=True)
    count = 0
    for chunk in batches(work, size):
        pending = chunk
        for attempt, cap in enumerate((2048, 4096, 6144)):
            result = engine.generate([item[2] for item in pending],
                                     [seed_for(item[0], attempt) for item in pending],
                                     [cap] * len(pending))
            retry = []
            with db:
                for item, output in zip(pending, result, strict=True):
                    key, task, _ = item
                    label = scalar_value(task, output['content']) if output['status'] == 'stop' else None
                    if (label is None or not output['thinking']) and attempt < 2 and output['status'] != 'context_limit':
                        retry.append(item)
                        continue
                    save(db, 'scalar', key, dict(label=label, attempts=attempt + 1,
                                                 status=output['status'], thinking=output['thinking'],
                                                 output_tokens=output.get('output_tokens', 0)))
            pending = retry
            if not pending:
                break
        count += len(chunk)
        print(f'scalar {count}/{len(work)}', flush=True)


def tool_message(output, step):
    calls = []
    for n, call in enumerate(output['tool_calls']):
        arguments = call['arguments']
        if isinstance(arguments, str):
            arguments = json.loads(arguments)
        calls.append(dict(id=f'call_{step}_{n}', type='function',
                          function=dict(name=call['name'], arguments=json.dumps(arguments))))
    content = output['content']
    fenced = re.fullmatch(r'```(?:json)?\s*\n(.*?)\n```', content, flags=re.S | re.I)
    if fenced:
        content = fenced[1].strip()
    return dict(valid=output['status'] == 'stop', status=output['status'],
                finish_reason='tool_calls' if calls else output['status'],
                message=dict(role='assistant', content='' if calls else content, tool_calls=calls))


def run_icd(engine, db, cases, size, index, index_digest):
    prompt = {phase: (PROMPT_PATH / ('icd_1.txt' if phase == 'first' else 'icd_2.txt')).read_text(encoding='utf-8')
              + '\n\nFor the final response, return one JSON object conforming to this schema:\n'
              + json.dumps(SCHEMA, separators=(',', ':')) for phase in ('first', 'context')}
    cfg = {'icd_database': str(index), 'icd_database_sha256': index_digest, 'index_candidates_per_query': 10}
    known = {r[0] for r in db.execute("select key from result where stage='icd'")}
    work = []
    for row in cases:
        for number, diagnosis in enumerate(row['entries'], 1):
            key = f"{row['id']}:{number}"
            if key not in known:
                work.append((key, row['text'], dict(input=dict(diagnosis_number=number, diagnosis=diagnosis),
                             phase='baseline', round=1, failures=0, complete=False, queries=[],
                             observed=[], blocked_queries=[], messages=messages(prompt['first'], diagnosis),
                             turns=0, thinking_turns=0, failures_by_type=Counter())))
    print(f'icd remaining {len(work)}', flush=True)
    queue = iter(work)
    pending = list(islice(queue, size))
    finished = last_report = 0
    while pending:
        for _, _, state in pending:
            state['turns'] += 1
        outcomes = engine.generate([state['messages'] for _, _, state in pending],
                                   [seed_for(key, state['turns'], state['phase']) for key, _, state in pending],
                                   [4096 if state['failures'] else 2048 for _, _, state in pending], True)
        continuing = []
        with db:
            for (key, note, state), output in zip(pending, outcomes, strict=True):
                step = state['turns']
                state['thinking_turns'] += output['thinking']
                try:
                    response = tool_message(output, step)
                    icd.apply_turn(state, response, {'ehr': note}, cfg, prompt['context'])
                    calls = response['message']['tool_calls']
                    if calls and output.get('reasoning'):
                        assistant = state['messages'][-len(calls) - 1]
                        assistant['reasoning'] = output['reasoning']
                except (ValueError, TypeError, KeyError, AttributeError) as exc:
                    state['failures'] += 1
                    error_type = output['status'] if output['status'] != 'stop' else type(exc).__name__
                    state['failures_by_type'][error_type] += 1
                if state['complete']:
                    selection = state['selection']
                    value = dict(codes=[c['icd_code'].replace('.', '') for c in selection['components']],
                                 first_codes=[c['icd_code'].replace('.', '') for c in state['baseline']['components']],
                                 confidence=selection['overall_confidence'], context=state['phase'] == 'context',
                                 thinking_turns=state['thinking_turns'], turns=step)
                    save(db, 'icd', key, value)
                elif state['failures'] >= 3 or step == 40 or state['round'] > 20:
                    save(db, 'icd', key, dict(codes=None, failed_phase=state['phase'], turns=step,
                                              thinking_turns=state['thinking_turns'], errors=state['failures_by_type']))
                else:
                    continuing.append((key, note, state))
        finished += len(pending) - len(continuing)
        pending = continuing + list(islice(queue, size - len(continuing)))
        if finished - last_report >= size or not pending:
            print(f'icd {finished}/{len(work)}', flush=True)
            last_report = finished


def freeze_inputs(directory, filename, inputs):
    # An immediate transaction makes the first shard's configuration visible
    # to every later shard before any model work begins.
    encoded = json.dumps(inputs, sort_keys=True)
    with closing(sqlite3.connect(directory / filename, timeout=30)) as db, db:
        db.execute("BEGIN IMMEDIATE")
        db.execute("CREATE TABLE IF NOT EXISTS configuration (id INTEGER PRIMARY KEY, value TEXT)")
        previous = db.execute("SELECT value FROM configuration WHERE id=1").fetchone()
        if previous is None:
            db.execute("INSERT INTO configuration VALUES (1, ?)", (encoded,))
        elif previous[0] != encoded:
            raise ValueError("Run inputs changed. Resume with the original arguments or use a new directory.")


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--shards', type=int, required=True)
    p.add_argument('--shard', type=int, required=True)
    p.add_argument('--gpus', type=int, default=2)
    p.add_argument('--batch-size', type=int, default=64)
    p.add_argument('--smoke', action='store_true')
    p.add_argument('--directory', type=Path, required=True)
    p.add_argument('--model', type=Path, required=True, help='Local Gemma 4 snapshot directory')
    p.add_argument('--index', type=Path, required=True)
    p.add_argument('--paper-replay', action='store_true',
                   help='Require the recorded Gemma snapshot name and index digest')
    args = p.parse_args()
    if not 0 <= args.shard < args.shards or min(args.batch_size, args.gpus) < 1:
        p.error('Check the shard, batch size and GPU count.')
    if not args.model.is_dir():
        p.error('Supply an existing local Gemma checkpoint directory.')
    index_digest = sha(args.index)
    if args.paper_replay and (args.model.resolve().name != REVISION or index_digest != INDEX_DIGEST):
        p.error('The Gemma snapshot or index differs from the published run.')
    cohort = args.directory / 'cases.jsonl'
    if args.smoke:
        args.directory.mkdir(parents=True, exist_ok=True)
        cases = [dict(id='synthetic', main=True, pod=True, entries=['Acute kidney injury', 'Asthma'],
                      text='History of Present Illness:\nCough.\nBrief Hospital Course:\nAcute kidney injury was diagnosed. '
                           'Appendectomy on hospital day 2. Discharged alive on hospital day 5.',
                      surgery_text='History of Present Illness:\nCough.\nBrief Hospital Course:\nAppendectomy on hospital day 2.')]
        db_path = args.directory / 'smoke.sqlite'
    else:
        with cohort.open(encoding='utf-8') as handle:
            cases = [row for row in map(json.loads, handle) if int(row['id']) % args.shards == args.shard]
        db_path = args.directory / f'shard-{args.shard:02}.sqlite'
    prompt_names = (*SCALARS, 'pod', 'icd_1', 'icd_2')
    freeze_inputs(args.directory, 'smoke_run.sqlite' if args.smoke else 'inference_run.sqlite', {
        'cohort_sha256': sha(cohort) if not args.smoke else None,
        'index_sha256': index_digest,
        'model_directory': str(args.model.resolve()),
        'model_config_sha256': sha(args.model / 'config.json'),
        'tokenizer_sha256': sha(args.model / 'tokenizer.json'),
        'prompt_sha256': {name: sha(PROMPT_PATH / f'{name}.txt') for name in prompt_names},
        'shards': args.shards,
        'gpus': args.gpus,
    })
    lock = nullcontext() if args.smoke else db_path.with_suffix('.lock').open('ab')
    with lock as lease, sqlite3.connect(db_path) as db:
        if lease is not None:
            from fcntl import LOCK_EX, LOCK_NB, flock
            try:
                flock(lease, LOCK_EX | LOCK_NB)
            except BlockingIOError:
                print(f'Shard {args.shard} is already running on another allocation', flush=True)
                return
        db.execute('create table if not exists result(stage text,key text,value text,primary key(stage,key))')
        if not args.smoke:
            expected_scalars = sum(len(SCALARS) * row['main'] + row['pod'] for row in cases)
            expected_icd = sum(len(row['entries']) for row in cases)
            recorded = dict(db.execute('select stage,count(*) from result group by stage'))
            if recorded.get('scalar', 0) == expected_scalars and recorded.get('icd', 0) == expected_icd:
                print(f'Shard {args.shard} already has all results', flush=True)
                return
        engine = Engine(args.gpus, args.model)
        run_scalars(engine, db, cases, args.batch_size)
        with TemporaryDirectory(prefix='mimic4-index-', dir=args.directory) as scratch:
            index = Path(scratch) / args.index.name
            shutil.copyfile(args.index, index)
            with index.open('rb') as handle:
                if file_digest(handle, 'sha256').hexdigest() != index_digest:
                    raise ValueError('The terminology index changed while copying it.')
            run_icd(engine, db, cases, args.batch_size, index, index_digest)
        if args.smoke:
            smoke = [(stage, key, json.loads(value)) for stage, key, value in db.execute('select * from result')]
            print(json.dumps(smoke), flush=True)
            assert len(smoke) == 10
            assert all(value.get('label') is not None and value['thinking'] if stage == 'scalar'
                       else value.get('codes') and value['thinking_turns'] for stage, _, value in smoke)


if __name__ == '__main__':
    main()
