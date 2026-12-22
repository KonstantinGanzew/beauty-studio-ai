"""Check isolated research wheels against their declared runtime dependencies."""
from importlib.metadata import distribution
import json

from packaging.requirements import Requirement

from beautystudio.model_store import ROOT
from training.marigold_reference import optional_environment


def check():
    optional_environment()
    catalog = json.loads((ROOT / 'data/examples/marigold-research-wheels-v1.json').read_text(encoding='utf-8'))
    failures = []
    for row in catalog['packages']:
        package = distribution(row['package'])
        if package.version != row['version']:
            failures.append(row['package'] + ': pinned version differs')
        for declaration in package.requires or []:
            requirement = Requirement(declaration)
            if requirement.marker and not requirement.marker.evaluate({'extra': ''}):
                continue
            try:
                installed = distribution(requirement.name).version
                if installed not in requirement.specifier:
                    failures.append(str(requirement) + ': incompatible installed version')
            except ModuleNotFoundError:
                failures.append(str(requirement) + ': missing')
    if failures:
        raise RuntimeError('; '.join(failures))
    from diffusers import MarigoldIntrinsicsPipeline
    print(json.dumps({'pipeline': MarigoldIntrinsicsPipeline.__name__, 'pinned_wheels': len(catalog['packages']),
                      'torch': distribution('torch').version, 'dependency_errors': failures}))


if __name__ == '__main__':
    check()
