import json
import re
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parent
TITLES = {
    'rootnav2013': 'RootNav: Navigating images of complex root architectures',
    'rootnav2019': 'RootNav 2.0: Deep learning for automatic navigation of complex plant root architectures',
    'rootnavdata2019': 'Supporting data for "RootNav 2.0: Deep learning for automatic navigation of complex plant root architectures"',
    'rootcomparison2026': 'A systematic comparison of transformers and ConvNets for root segmentation across nine datasets',
    'chronoroot2026': 'ChronoRoot 2.0: An open AI-powered platform for 2D temporal plant phenotyping',
    'rootlength2024': 'Automatic root length estimation from images acquired in situ without segmentation',
    'fernandez2022': 'High-throughput and automatic structural and developmental root phenotyping on Arabidopsis seedlings',
    'rootpose2024': 'Fast and efficient root phenotyping via pose estimation',
    'rootfoundation2026': 'A root foundation model for zero-shot segmentation',
    'rootdiffusion2026': 'Diffusion-based synthetic pretraining for segmenting roots in soil from rhizotron images',
    'rootex2025': 'RootEx: An automated method for barley root system extraction and evaluation',
    'facrsa2025': 'faCRSA: An automated pipeline for high-throughput analysis of crop root system architecture',
    'hierseg2022': 'Deep hierarchical semantic segmentation',
    'picon2025': 'Taxonomic hierarchical loss function for enhanced crop and weed phenotyping in multi-task semantic segmentation',
    'resnet2016': 'Deep residual learning for image recognition',
    'groupnorm2018': 'Group normalization',
    'adamw2017': 'Decoupled weight decay regularization',
    'nnunet2021': 'nnU-Net: A self-configuring method for deep learning-based biomedical image segmentation',
    'nnunet2024': 'nnU-Net revisited: A call for rigorous validation in 3D medical image segmentation',
    'metrics2024': 'Metrics reloaded: Recommendations for image analysis validation',
    'pitfalls2024': 'Understanding metric-related pitfalls in image analysis validation',
    'checkpoint2026': "Don't stop me now: How validation criteria affect checkpoint selection and early stopping",
    'rsml2015': 'Root System Markup Language: Toward a unified root architecture description language',
    'planttransfer2018': 'Two-step transfer learning for semantic plant segmentation',
}


def tex(s):
    accents = {'\u0301': "'", '\u0300': '`', '\u0302': '^', '\u0308': '"', '\u0303': '~',
               '\u030c': 'v', '\u0327': 'c', '\u0304': '=', '\u0306': 'u', '\u030a': 'r'}
    special = {'ł': r'\l{}', 'Ł': r'\L{}', 'ø': r'\o{}', 'Ø': r'\O{}', 'ß': r'\ss{}',
               'æ': r'\ae{}', 'œ': r'\oe{}', '–': '--', '—': '---', '’': "'", '\u00a0': ' '}
    out = []
    for ch in s:
        if ch in special:
            out.append(special[ch])
        elif ch in '&%_#':
            out.append('\\' + ch)
        else:
            n = unicodedata.normalize('NFD', ch)
            if len(n) == 2 and n[1] in accents:
                out.append('\\' + accents[n[1]] + '{' + n[0] + '}')
            else:
                out.append(ch)
    return ''.join(out)


def author(a):
    family, given = a.get('family'), a.get('given')
    if not family:
        given, family = a['name'].rsplit(' ', 1)
    initials = ' '.join('-'.join(x[0].upper() + '.' for x in part.split('-') if x)
                        for part in re.findall(r'[A-Za-zÀ-ž]+(?:-[A-Za-zÀ-ž]+)*', given or ''))
    return family, tex(family + (', ' + initials if initials else ''))


def main():
    data = json.loads((ROOT / 'reference_sources.json').read_text())
    records = data['references'] if 'references' in data else list(data.values())
    for r in records:
        if r['key'] == 'adamw2019':
            r['key'] = 'adamw2017'
            r['publication_status'] = 'PREPRINT; cited as the verified 2017 arXiv version, not an unverified 2019 proceedings record'
        assert r['verification_status'] == 'live_registry_verified'
        assert r['authors'] and r['year'] and r['source_url']
    body = '\n'.join(p.read_text() for p in ROOT.glob('*.tex') if p.name != 'references.tex')
    cited = {k.strip() for match in re.findall(r'\\cite\w*(?:\[[^\]]*\])?\{([^{}]+)\}', body) for k in match.split(',')}
    assert cited == {r['key'] for r in records}, (cited - {r['key'] for r in records}, {r['key'] for r in records} - cited)
    records.sort(key=lambda r: (tuple(author(a)[0].casefold() for a in r['authors']),
                                r['year'], r['title'].casefold()))
    lines = [r'\begin{thebibliography}{99}', r'\small\singlespacing', r'\setlength{\itemsep}{6pt}']
    for r in records:
        names = [author(a)[1] for a in r['authors']]
        families = [author(a)[0] for a in r['authors']]
        short = tex(families[0] + (' et al.' if len(names) > 2 else (' and ' + families[1] if len(names) == 2 else '')))
        if r['key'] == 'rootfoundation2026':
            short = tex(', '.join(families[:-1]) + ', and ' + families[-1])
        elif r['key'] == 'rootcomparison2026':
            short = tex(', '.join(families[:3]) + ', et al.')
        year = str(r['year']) + ('a' if r['key'] == 'rootnav2019' else 'b' if r['key'] == 'rootnavdata2019' else '')
        if len(names) > 20:
            joined = ', '.join(names[:19]) + r', \ldots, ' + names[-1]
        elif len(names) > 1:
            joined = ', '.join(names[:-1]) + r', \& ' + names[-1]
        else:
            joined = names[0]
        m = r['registry_metadata']
        venue = (m.get('container-title') or [''])[-1]
        kind = m.get('type', '')
        title = tex(TITLES[r['key']])
        if r['key'] == 'rootnavdata2019':
            details = r'\textit{' + title + r'} [Data set]. ' + tex(m['publisher']) + '.'
        elif kind in ('posted-content', 'preprint'):
            archive = 'bioRxiv' if r['key'] in ('rootfoundation2026', 'rootdiffusion2026') else 'arXiv'
            details = r'\textit{' + title + r'} [Preprint]. ' + archive + '.'
        elif kind in ('book-chapter', 'proceedings-article'):
            details = title + '. In ' + r'\textit{' + tex(venue) + '}'
            if m.get('page'):
                details += ' (pp. ' + tex(m['page']).replace('-', '--') + ')'
            details += '. ' + tex(m.get('publisher', '')) + '.'
        else:
            details = title + '. ' + r'\textit{' + tex(venue)
            if m.get('volume'):
                details += ', ' + m['volume']
            details += '}'
            if m.get('issue'):
                details += '(' + m['issue'] + ')'
            loc = m.get('article-number') or m.get('page')
            if loc:
                details += ', ' + (('Article ' + loc) if m.get('article-number') else tex(loc).replace('-', '--'))
            details += '.'
        url = 'https://doi.org/' + r['DOI']
        lines.append(r'\bibitem[' + short + '(' + year + ')]{' + r['key'] + '}\n' +
                     joined + ' (' + year + '). ' + details + ' ' + r'\url{' + url + '}')
    lines.append(r'\end{thebibliography}')
    (ROOT / 'references.tex').write_text('\n\n'.join(lines) + '\n')
    (ROOT / 'reference_sources.json').write_text(json.dumps({r['key']: r for r in records}, ensure_ascii=False, indent=2) + '\n')
    print('Bibliography:', len(records), 'live-verified records; citation parity exact; recent >=2023:', sum(r['year'] >= 2023 for r in records))


if __name__ == '__main__':
    main()
