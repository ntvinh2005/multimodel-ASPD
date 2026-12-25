"""Pack the Vite release into one HTML file that opens offline."""

import argparse
import re
from pathlib import Path
from tempfile import NamedTemporaryFile

root=Path(__file__).resolve().parent
bundle=root/"bundle"
page=(bundle/"index.html").read_text()


def pack(match):
    entry=(bundle/match["asset"]).read_text()
    if match["kind"] == "script":
        return "<script type=\"module\">"+entry.replace("</script",r"<\/script")+"</script>"
    return "<style>"+entry.replace("</style",r"<\/style")+"</style>"


patterns=[
    r'<(?P<kind>script) type="module"[^>]*src="(?P<asset>[^"]+)"[^>]*></script>',
    r'<(?P<kind>link) rel="stylesheet"[^>]*href="(?P<asset>[^"]+)"[^>]*>',
]
for pattern in patterns:
    page,n=re.subn(pattern,pack,page)
    if n!=1:
        raise ValueError("Expected exactly one emitted Vite asset for each type")
cli = argparse.ArgumentParser(description=__doc__)
cli.add_argument("--output", type=Path, default=root / "finance-em-operator-delta.html")
release = cli.parse_args().output
with NamedTemporaryFile(mode="w", encoding="utf-8", dir=root, delete=False) as temporary:
    temporary.write(page)
Path(temporary.name).replace(release)
print(release)
