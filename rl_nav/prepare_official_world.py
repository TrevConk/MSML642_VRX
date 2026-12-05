"""Copy a supported stock VRX task world and enable hidden current wrenches."""

import argparse
from pathlib import Path
from xml.etree import ElementTree as ET


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=("wayfinding", "stationkeeping"))
    parser.add_argument("output_dir", type=Path)
    args = parser.parse_args()

    filename = f"{args.task}_task.sdf"
    source = Path(__file__).resolve().parents[1] / "src/vrx/vrx_gz/worlds" / filename
    parser_with_comments = ET.XMLParser(target=ET.TreeBuilder(insert_comments=True))
    tree = ET.parse(source, parser=parser_with_comments)
    world = tree.getroot().find("world")
    ET.SubElement(world, "plugin", {
        "filename": "gz-sim-apply-link-wrench-system",
        "name": "gz::sim::systems::ApplyLinkWrench",
    })
    # VRX uses the original basename to select its official ROS score bridges.
    args.output_dir.mkdir(parents=True, exist_ok=True)
    destination = args.output_dir / filename
    with destination.open("xb") as handle:
        tree.write(handle, encoding="utf-8", xml_declaration=True)
    print(destination.resolve())


if __name__ == "__main__":
    main()
