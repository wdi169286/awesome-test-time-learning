"""Refresh release hashes only after validating public content and scientific inventory."""
import json
from public_checks import ROOT, public_files, sha256, validate

if __name__ == '__main__':
    report = validate(check_manifest=False)
    manifest = {
        'version': 1,
        'scope': 'Public literature collection, scientific implementations and declared observations',
        'unpublished_manuscript_included': False,
        'files': {
            p.relative_to(ROOT).as_posix(): sha256(p)
            for p in public_files() if p.name != 'repository_manifest.json'
        },
    }
    (ROOT / 'repository_manifest.json').write_text(json.dumps(manifest, indent=2) + '\n', encoding='utf-8', newline='\n')
    print(json.dumps({'status': 'passed', 'manifest_files': len(manifest['files']), 'public_checks': report}, indent=2))
