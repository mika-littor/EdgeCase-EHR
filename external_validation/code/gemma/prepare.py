"""Select and link the private MIMIC-IV samples for the local Gemma validation."""

from collections import Counter, defaultdict
from datetime import date
from hashlib import sha256
from pathlib import Path
import csv
import json
import re

import argparse
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT), str(ROOT / 'external_validation/code')]
from mimic_cohort import phenotypes, HOSP, DISCHARGE
from task_labeling.pipeline.sections import diagnoses


SIZE = 500
SEED = 'mimic-label-gemma4-20261208-v1'
SCALARS = ('mortality', 'surgery', 'sepsis', 'ahf', 'ali', 'aki', 'alf')
HEADERS = (
    'Name', 'Unit No', 'Admission Date', 'Discharge Date', 'Date of Birth', 'Sex',
    'Service', 'Allergies', 'Attending', 'Chief Complaint',
    'Major Surgical or Invasive Procedures?', 'History of Present Illness',
    'Past Medical History', 'Social History', 'Family History', 'Physical Exam',
    'Pertinent Results', 'Brief Hospital Course', 'Medications on Admission',
    'Discharge Medications', 'Discharge Disposition', 'Discharge Diagnos(?:is|es)',
    'Discharge Condition', 'Discharge Instructions', 'Follow[ -]?up(?: Instructions| Appointments)?',
    'Discharge Destination', 'Discharge Status', 'Discharge Physical Exam',
    'Disposition', 'Condition on Discharge', 'Completed by',
)
HEADER = re.compile(r'(?im)^[ \t]*(' + '|'.join(HEADERS) + r')[ \t]*:[ \t]*')
EMPTY = re.compile(r'(?:[\s._*\-]*|none(?: recorded| documented| performed| this admission)?|'
                   r'n/?a|n\.a\.|not applicable|no(?: major)?(?: surgical)?(?: or invasive)? procedures?'
                   r'(?: performed| this admission)?)', re.I)
DX_SUBHEAD = re.compile(r'(?im)^[ \t]*(?:primary|principal|secondary|other)'
                        r'(?: discharge)? diagnos(?:is|es)[ \t]*:?[ \t]*')
# Conservative PCS proxy: open or percutaneous endoscopic therapeutic root
# operations. Require all matching operations to share one date for POD.
OPERATIVE_ROOTS = set('1245678BDFGHJKLMNPQRSTUVWXYZ') - {'J'}


def read_csv(path):
    with path.open(encoding='utf-8-sig', newline='') as handle:
        yield from csv.DictReader(handle)


def split_sections(note):
    headers = list(HEADER.finditer(note))
    sections = defaultdict(list)
    for index, header in enumerate(headers):
        end = headers[index + 1].start() if index + 1 < len(headers) else len(note)
        sections[header[1].casefold()].append(note[header.end():end].strip())
    return sections


def diagnosis_entries(sections):
    values = []
    for key in ('discharge diagnosis', 'discharge diagnoses'):
        for block in sections[key]:
            block = DX_SUBHEAD.sub('', block)
            values.extend(diagnoses('Discharge Diagnosis:\n' + block))
    return list(dict.fromkeys(values))


def surgery_section(sections):
    present = any(key in sections for key in ('major surgical or invasive procedure',
                                               'major surgical or invasive procedures'))
    bodies = sections['major surgical or invasive procedure'] + sections['major surgical or invasive procedures']
    has_text = any(bodies)
    has_entry = any(not EMPTY.fullmatch(value.strip().rstrip('.')) for value in bodies)
    return present, int(has_text), int(has_entry)


def surgery_input(text, sections):
    names = ('History of Present Illness', 'Brief Hospital Course')
    parts = [name + ':\n' + '\n\n'.join(sections[name.casefold()]) for name in names
             if any(sections[name.casefold()])]
    return '\n\n'.join(parts) if parts else text


def procedure_dates(admissions):
    dates = defaultdict(set)
    for row in read_csv(HOSP / 'procedures_icd.csv'):
        hadm = row['hadm_id']
        code = row['icd_code'].strip().upper()
        if (hadm in admissions and row['subject_id'] == admissions[hadm]['subject_id']
                and row['icd_version'] == '10' and len(code) == 7
                and code[0] == '0' and code[2] in OPERATIVE_ROOTS and code[4] in '04'):
            if row['chartdate']:
                dates[hadm].add(row['chartdate'])
    days = {}
    for hadm, possible in dates.items():
        if len(possible) != 1:
            continue
        op = date.fromisoformat(next(iter(possible)))
        adm = admissions[hadm]
        endpoint = date.fromisoformat((adm['deathtime'] or adm['dischtime'])[:10])
        if date.fromisoformat(adm['admittime'][:10]) <= op <= endpoint:
            days[hadm] = (endpoint - op).days
    return days


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--directory', type=Path, required=True)
    parser.add_argument('--sample-size', type=int, default=SIZE)
    parser.add_argument('--seed', default=SEED)
    args = parser.parse_args()
    if args.sample_size < 1:
        parser.error('Sample size must be positive.')
    private = args.directory
    private.mkdir(parents=True, exist_ok=False)
    csv.field_size_limit(10_000_000)
    admissions = {r['hadm_id']: r for r in read_csv(HOSP / 'admissions.csv')}
    codes = defaultdict(set)
    has_icd9 = set()
    for row in read_csv(HOSP / 'diagnoses_icd.csv'):
        hadm = row['hadm_id']
        if row['subject_id'] != admissions[hadm]['subject_id']:
            raise ValueError('An ICD admission join disagreed on patient ID')
        if row['icd_version'] != '10':
            has_icd9.add(hadm)
        elif row['icd_code'].strip():
            codes[hadm].add(row['icd_code'].strip().upper().replace('.', ''))
    days = procedure_dates(admissions)
    notes = DISCHARGE
    latest = {}
    for row in read_csv(notes):
        hadm = row['hadm_id']
        if (hadm not in codes or hadm in has_icd9 or row['note_type'] != 'DS'
                or not row['text'].strip() or row['subject_id'] != admissions[hadm]['subject_id']):
            continue
        key = (row['storetime'], int(row['note_seq']), row['note_id'])
        if hadm not in latest or key > latest[hadm]:
            latest[hadm] = key
    ranked = sorted(latest, key=lambda h: sha256(f'{args.seed}|{h}'.encode()).digest())
    main_set = set(ranked[:args.sample_size])
    clinical = {}
    for row in read_csv(notes):
        hadm = row['hadm_id']
        if hadm not in latest or latest[hadm][-1] != row['note_id']:
            continue
        text = row['text']
        sections = split_sections(text)
        present, literal, entry = surgery_section(sections)
        clinical[hadm] = (bool(diagnosis_entries(sections)), present, literal, entry)
    assert len(latest) == len(clinical)
    icd_set = set([h for h in ranked if clinical[h][0]][:args.sample_size])
    pod_set = set([h for h in ranked if clinical[h][3] and h in days][:args.sample_size])
    if min(map(len, (main_set, icd_set, pod_set))) != args.sample_size:
        raise ValueError('At least one validation subset has too few eligible admissions.')
    selected = main_set | icd_set | pod_set
    output = private / 'cases.jsonl'
    seen = set()
    counts = Counter()
    with output.with_suffix('.tmp').open('w', encoding='utf-8') as handle:
        for row in read_csv(notes):
            hadm = row['hadm_id']
            if hadm not in selected or latest[hadm][-1] != row['note_id']:
                continue
            assert hadm not in seen
            seen.add(hadm)
            text = row['text']
            sections = split_sections(text)
            _, present, literal, surgery = clinical[hadm]
            references = phenotypes(codes[hadm])
            references['any_aof'] = max(references[t] for t in ('ahf', 'ali', 'aki', 'alf'))
            references.update(mortality=int(admissions[hadm]['hospital_expire_flag']), surgery=surgery,
                              surgery_literal=literal, pod=days.get(hadm))
            entries = diagnosis_entries(sections) if hadm in icd_set else []
            counts['diagnosis_entries'] += len(entries)
            if hadm in main_set:
                counts.update({key: references[key] for key in (*SCALARS, 'surgery_literal', 'any_aof')})
                counts['surgery_header_missing'] += not present
                counts['surgery_both_prompt_sections_missing'] += not any(
                    any(sections[label]) for label in ('history of present illness', 'brief hospital course'))
            handle.write(json.dumps(dict(id=hadm, main=hadm in main_set, pod=hadm in pod_set, text=text,
                                         surgery_text=surgery_input(text, sections) if hadm in main_set else None,
                                         references=references, entries=entries, codes=sorted(codes[hadm]))) + '\n')
    assert seen == selected
    output.with_suffix('.tmp').replace(output)
    summary = dict(seed=args.seed, eligible_admissions=len(ranked), main_admissions=len(main_set),
                   icd_admissions=len(icd_set), pod_admissions=len(pod_set), unique_admissions=len(seen),
                   main_icd_overlap=len(main_set & icd_set), main_pod_overlap=len(main_set & pod_set),
                   eligible_icd=sum(c[0] for c in clinical.values()),
                   eligible_pod=sum(clinical[h][3] for h in days if h in clinical), counts=dict(counts))
    (private / 'cohort_summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps(summary), flush=True)


if __name__ == '__main__':
    main()
