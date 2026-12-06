"""Extract the supplied final simulation data next to the Python scripts."""
from pathlib import Path
from zipfile import ZipFile
ROOT=Path(__file__).resolve().parent
with ZipFile(ROOT/'data.zip') as z:
    assert z.testzip() is None
    for name in z.namelist():
        target=(ROOT/name).resolve()
        if not target.is_relative_to(ROOT.resolve()):raise ValueError('Unsafe archive path')
    z.extractall(ROOT)
print('Final simulation data extracted to results/')
