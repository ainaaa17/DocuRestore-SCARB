
from pathlib import Path
from collections import defaultdict
import hashlib

from PIL import Image

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"

groups = defaultdict(list)

for subset in ["val", "test", "final_test"]:

    paths = sorted(
        (DATA / subset / "gt").glob("*.png")
    )

    print(f"{subset}: {len(paths)} reference images")

    for path in paths:

        with Image.open(path) as source:
            image = source.convert("L")

            content = (
                str(image.size).encode()
                + image.tobytes()
            )

            fingerprint = hashlib.sha256(
                content
            ).hexdigest()

        groups[fingerprint].append(
            (subset, path.name)
        )

print("\nDUPLICATE DOCUMENT GROUPS")

duplicates = 0
cross_subset = 0

for members in groups.values():

    if len(members) > 1:

        duplicates += 1

        subsets = {
            subset for subset, name in members
        }

        if len(subsets) > 1:
            cross_subset += 1
            print("\nCross-subset overlap:")
        else:
            print("\nWithin-subset duplicate:")

        for subset, name in members:
            print(f"  {subset}/{name}")

print("\nSUMMARY")
print("Unique exact reference images:", len(groups))
print("Duplicate groups:", duplicates)
print("Cross-subset overlap groups:", cross_subset)

for subset in ["val", "test", "final_test"]:

    unique_count = sum(
        any(s == subset for s, n in members)
        for members in groups.values()
    )

    print(
        f"{subset} unique references: {unique_count}"
    )

print("\nVerification completed.")
