"""Writes each Rust block of the README as a program of examples/mistralrs-0.9 (src/bin/readme_N.rs), for cargo check to
compile them on mistral.rs itself. A block with no main gets one: its lines in it, or after it when they are items."""

import pathlib
import re

root = pathlib.Path(__file__).resolve().parent.parent
bins = root / "examples" / "mistralrs-0.9" / "src" / "bin"
bins.mkdir(parents=True, exist_ok=True)
for old in bins.glob("readme_*.rs"):
    old.unlink()
blocks = re.findall(r"```rust\n(.*?)```", (root / "README.md").read_text(), re.S)
for n, block in enumerate(blocks, 1):
    if "fn main" not in block:
        uses = "".join(line + "\n" for line in block.splitlines() if line.startswith("use "))
        body = "".join(line + "\n" for line in block.splitlines() if not line.startswith("use "))
        if re.search(r"^(async )?fn ", body, re.M):
            block = f"{uses}{body}\nfn main() {{}}\n"
        else:
            block = f"{uses}\nfn main() {{\n{body}}}\n"
    (bins / f"readme_{n}.rs").write_text(block)
print(f"{len(blocks)} blocks in {bins}")
