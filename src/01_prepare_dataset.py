"""Prepare a reproducible candidate analysis table from IPI_District_Data.xlsx.

Uses only the Python standard library to read the .xlsx archive, which is a ZIP
file containing XML. It does not edit or overwrite the supplied workbook.
"""
import argparse
import csv
import json
import re
import unicodedata
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
import xml.etree.ElementTree as ET

NS = {'m': 'http://schemas.openxmlformats.org/spreadsheetml/2006/main',
      'r': 'http://schemas.openxmlformats.org/officeDocument/2006/relationships'}

SLUGS = {
    10: 'health_insurance',
    20: 'antenatal_care_4plus',
    37: 'institutional_delivery',
    61: 'under5_mortality_probability',
    71: 'child_stunting',
    72: 'child_underweight',
    73: 'child_wasting',
    85: 'women_underweight',
    95: 'electricity',
    96: 'clean_cooking_fuel',
    100: 'improved_sanitation',
    101: 'improved_drinking_water',
    111: 'female_school_attendance',
    115: 'men_literacy',
    116: 'women_literacy',
    117: 'population_under15',
}

# Every alias is explicit and will be logged in the output crosswalk.
ALIASES = {
    ('andhra pradesh', 'alluri sitharamaraju'): ('alluri sitharama raju', 'name spelling variant', 'Official list spelling differs from IPI district label.'),
    ('andhra pradesh', 'y s r kadapa'): ('y s r', 'legacy label', 'IPI dictionary labels the district as Y.S.R.; validate against historical geography.'),
    ('bihar', 'purnea'): ('purnia', 'name spelling variant', 'Common spelling variant.'),
    ('chhattisgarh', 'kondagaon'): ('kodagaon', 'source spelling variant', 'IPI dictionary spells the name Kodagaon.'),
    ('chhattisgarh', 'kanker'): ('uttar bastar kanker', 'full district name', 'IPI dictionary uses Uttar Bastar Kanker.'),
    ('gujarat', 'dahod'): ('dohad', 'name spelling variant', 'IPI dictionary spells the name Dohad.'),
    ('haryana', 'mewat'): ('mewat', 'same label', 'Mewat is retained in the IPI geography; Nuh is a later renaming.'),
    ('jammu and kashmir', 'baramula'): ('baramula', 'same label', 'Same label in IPI data.'),
    ('jharkhand', 'hazaribag'): ('hazaribagh', 'name spelling variant', 'Common spelling variant.'),
    ('madhya pradesh', 'khandwa'): ('khandwa east nimar', 'expanded label', 'IPI dictionary labels Khandwa (East Nimar).'),
    ('rajasthan', 'dholpur'): ('dhaulpur', 'name spelling variant', 'IPI dictionary spells the name Dhaulpur.'),
    ('sikkim', 'soreng'): ('west district', 'historical boundary alias', 'The launch-era appraisal lists West Sikkim; the IPI geography uses West District. Confirm boundary treatment before final causal claims.'),
    ('punjab', 'ferozepur'): ('firozpur', 'name spelling variant', 'Common spelling variant.'),
    ('telangana', 'asifabad'): ('kumuram bheem asifabad', 'expanded label', 'IPI dictionary labels Kumuram Bheem (Asifabad).'),
    ('telangana', 'bhupalpally'): ('jayashankar bhupalapally', 'expanded label', 'IPI dictionary labels Jayashankar Bhupalapally.'),
    ('uttar pradesh', 'shravasti'): ('shrawasti', 'name spelling variant', 'Common spelling variant.'),
    ('uttarakhand', 'haridwar'): ('hardwar', 'name spelling variant', 'IPI dictionary spells the name Hardwar.'),
}


def normalize(value):
    value = unicodedata.normalize('NFKD', str(value or '')).encode('ascii', 'ignore').decode('ascii').lower()
    value = value.replace('&', ' and ')
    return ' '.join(re.sub(r'[^a-z0-9]+', ' ', value).split())


def normalize_state(value):
    value = normalize(value)
    return {'orissa': 'odisha', 'uttaranchal': 'uttarakhand'}.get(value, value)


def sheet_paths(zf):
    workbook = ET.parse(zf.open('xl/workbook.xml')).getroot()
    relationships = ET.parse(zf.open('xl/_rels/workbook.xml.rels')).getroot()
    targets = {item.attrib['Id']: item.attrib['Target'] for item in relationships}
    result = {}
    for sheet in workbook.find('m:sheets', NS):
        rel_id = sheet.attrib['{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id']
        target = targets[rel_id].lstrip('/')
        if not target.startswith('xl/'):
            target = 'xl/' + target
        result[sheet.attrib['name']] = target
    return result


def shared_strings(zf):
    root = ET.parse(zf.open('xl/sharedStrings.xml')).getroot()
    return [''.join(t.text or '' for t in item.findall('.//m:t', NS))
            for item in root.findall('m:si', NS)]


def worksheet_rows(zf, path, strings):
    with zf.open(path) as stream:
        for _, element in ET.iterparse(stream, events=('end',)):
            if not element.tag.endswith('}row'):
                continue
            values = {}
            for cell in element.findall('m:c', NS):
                match = re.match(r'[A-Z]+', cell.attrib.get('r', ''))
                if not match:
                    continue
                column = match.group()
                value_node = cell.find('m:v', NS)
                cell_type = cell.attrib.get('t')
                if cell_type == 's' and value_node is not None:
                    value = strings[int(value_node.text)]
                elif cell_type == 'inlineStr':
                    value = ''.join(t.text or '' for t in cell.findall('.//m:t', NS))
                else:
                    value = value_node.text if value_node is not None else ''
                values[column] = value
            yield int(element.attrib.get('r', '0')), values
            element.clear()


def read_official_list(path):
    with Path(path).open('r', newline='', encoding='utf-8-sig') as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != 112:
        raise ValueError(f'Expected 112 ADP list entries; found {len(rows)} in {path}')
    return rows


def as_float(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--ipi-xlsx', required=True, help='Path to IPI_District_Data.xlsx')
    parser.add_argument('--adp-list-csv', default='data/raw/adp_official_list.csv')
    parser.add_argument('--outdir', default='data/processed')
    args = parser.parse_args()
    output_dir = Path(args.outdir)
    output_dir.mkdir(parents=True, exist_ok=True)
    official = read_official_list(args.adp_list_csv)

    with zipfile.ZipFile(args.ipi_xlsx) as zf:
        paths = sheet_paths(zf)
        if 'Label Dictionary' not in paths or 'Indicator-District Data' not in paths:
            raise ValueError(f'Expected IPI sheets not found. Found: {list(paths)}')
        strings = shared_strings(zf)
        districts = {}
        indicator_labels = {}
        for row_number, row in worksheet_rows(zf, paths['Label Dictionary'], strings):
            if row_number < 3:
                continue
            # A/B is the district ID/name dictionary; G/H is the indicator ID/name dictionary.
            if row.get('A') and row.get('B') and row.get('D'):
                districts[row['A']] = {
                    'district_id': row['A'], 'district_name': row['B'].strip(),
                    'state_id': row.get('C', ''), 'state_name': row['D'].strip()
                }
            if row.get('G') and row.get('H'):
                try:
                    indicator_labels[int(row['G'])] = row['H'].strip()
                except ValueError:
                    pass

        district_index = defaultdict(list)
        for district in districts.values():
            district_index[(normalize_state(district['state_name']), normalize(district['district_name']))].append(district)

        crosswalk = []
        matched_ids = []
        for item in official:
            state_key = normalize_state(item['state'])
            name_key = normalize(item['official_district_name'])
            alias = ALIASES.get((state_key, name_key))
            target_key = alias[0] if alias else name_key
            candidates = district_index.get((state_key, target_key), [])
            out_row = {
                **item, 'matched_district_id': '', 'matched_district_name': '',
                'matched_state_name': '', 'match_status': 'unmatched', 'match_method': '', 'notes': ''
            }
            if len(candidates) == 1:
                district = candidates[0]
                out_row.update({
                    'matched_district_id': district['district_id'],
                    'matched_district_name': district['district_name'],
                    'matched_state_name': district['state_name'],
                    'match_status': 'matched'
                })
                if alias:
                    out_row['match_method'] = alias[1]
                    out_row['notes'] = alias[2]
                else:
                    out_row['match_method'] = 'normalized_exact_match'
                    out_row['notes'] = 'State and district labels match after punctuation/spacing normalization.'
                matched_ids.append(district['district_id'])
            elif len(candidates) > 1:
                out_row.update({'match_status': 'ambiguous', 'notes': 'Multiple candidate district IDs; manual review required.'})
            else:
                out_row['notes'] = 'No exact or approved-alias match; treatment not assigned automatically.'
            crosswalk.append(out_row)

        status_counts = Counter(row['match_status'] for row in crosswalk)
        if status_counts.get('matched') != 112 or len(set(matched_ids)) != 112:
            crosswalk_path = output_dir / 'adp_official_list_crosswalk.csv'
            with crosswalk_path.open('w', newline='', encoding='utf-8-sig') as stream:
                writer = csv.DictWriter(stream, fieldnames=list(crosswalk[0].keys()))
                writer.writeheader(); writer.writerows(crosswalk)
            raise ValueError(f'Crosswalk is not one-to-one: {dict(status_counts)}; unique IDs={len(set(matched_ids))}. Review {crosswalk_path}')

        with (output_dir / 'adp_official_list_crosswalk.csv').open('w', newline='', encoding='utf-8-sig') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(crosswalk[0].keys()))
            writer.writeheader(); writer.writerows(crosswalk)

        selected = set(SLUGS)
        values = {}
        district_ids = set()
        for row_number, row in worksheet_rows(zf, paths['Indicator-District Data'], strings):
            if row_number == 1:
                continue
            district_id = (row.get('A') or '').strip()
            indicator_text = (row.get('B') or '').strip()
            if not district_id or not indicator_text:
                continue
            try:
                indicator_id = int(indicator_text)
            except ValueError:
                continue
            district_ids.add(district_id)
            if indicator_id not in selected:
                continue
            key = (district_id, indicator_id)
            if key in values:
                raise ValueError(f'Duplicate district-indicator record: {key}')
            values[key] = {
                'prevalence_2021': as_float(row.get('C')),
                'ci2021_lb': as_float(row.get('D')),
                'ci2021_ub': as_float(row.get('E')),
                'prevalence_2016': as_float(row.get('K')),
                'ci2016_lb': as_float(row.get('L')),
                'ci2016_ub': as_float(row.get('M')),
                'change_pp': as_float(row.get('P')),
            }

    treated_ids = set(matched_ids)
    data = []
    for district_id in sorted(district_ids, key=lambda x: int(x)):
        district = districts.get(district_id)
        if district is None:
            raise ValueError(f'District ID {district_id} has data but no name mapping.')
        row = {
            'district_id': district_id, 'district_name': district['district_name'],
            'state_id': district['state_id'], 'state_name': district['state_name'],
            'adp_treated': 1 if district_id in treated_ids else 0
        }
        for indicator_id, slug in SLUGS.items():
            record = values.get((district_id, indicator_id), {})
            row[f'{slug}_2016'] = record.get('prevalence_2016')
            row[f'{slug}_2021'] = record.get('prevalence_2021')
            if indicator_id in (71, 72, 73):
                row[f'{slug}_change_pp'] = record.get('change_pp')
                row[f'{slug}_2016_ci_lower'] = record.get('ci2016_lb')
                row[f'{slug}_2016_ci_upper'] = record.get('ci2016_ub')
                row[f'{slug}_2021_ci_lower'] = record.get('ci2021_lb')
                row[f'{slug}_2021_ci_upper'] = record.get('ci2021_ub')
        data.append(row)

    if len(data) != 720 or sum(row['adp_treated'] for row in data) != 112:
        raise ValueError(f'Expected 720 district rows and 112 treated; got {len(data)} rows and {sum(row["adp_treated"] for row in data)} treated.')

    data_path = output_dir / 'ipi_nutrition_analysis_candidates.csv'
    with data_path.open('w', newline='', encoding='utf-8-sig') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(data[0].keys()))
        writer.writeheader(); writer.writerows(data)

    missing = {key: sum(row.get(key) in ('', None) for row in data) for key in data[0]}
    audit_path = output_dir / 'data_audit.txt'
    with audit_path.open('w', encoding='utf-8') as stream:
        stream.write('PRABHAVAI STEP 1 — DATA AUDIT\n\n')
        stream.write(f'Rows in analysis table: {len(data)}\n')
        stream.write(f'ADP-treated districts (provisional crosswalk): {sum(row["adp_treated"] for row in data)}\n')
        stream.write(f'Comparison districts: {len(data) - sum(row["adp_treated"] for row in data)}\n')
        stream.write(f'Official list mapping: {status_counts.get("matched", 0)}/112 matched; {len(set(matched_ids))} unique data IDs\n\n')
        stream.write('Selected indicators: ' + '; '.join(f'{key}={indicator_labels.get(key, "unknown")}' for key in sorted(selected)) + '\n\n')
        stream.write('Columns with missing values:\n')
        for column, count in missing.items():
            if count:
                stream.write(f'  {column}: {count}\n')
        stream.write('\nCaution: treatment mapping is provisional. In particular, the Soreng/West District match uses historical geography and must be reviewed before causal claims.\n')
    print(f'Created {data_path} ({len(data)} district rows).')
    print(f'Created {output_dir / "adp_official_list_crosswalk.csv"} (112 mapped rows).')
    print(f'Created {audit_path}.')
    print('Indicator names:', {key: indicator_labels.get(key, 'unknown') for key in sorted(selected)})
    print('Treatment count:', sum(row['adp_treated'] for row in data), 'comparison:', len(data) - sum(row['adp_treated'] for row in data))
    print('Missing values:', {key: value for key, value in missing.items() if value})


if __name__ == '__main__':
    main()
