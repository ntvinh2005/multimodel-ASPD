"""List distinct archived responses for qualitative reading, without scoring keywords."""

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run",type=Path)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    data=[]
    for file in sorted(args.run.glob("stance-*.json")):
        groups=defaultdict(list)
        for owner,arms in json.loads(file.read_text()).items():
            for arm,record in arms.items():
                for response in record["responses"]:
                    groups[owner,response["text"]].append({"arm":arm,"seed":response["seed"],"stop":response["stop"]})
        for (owner,text),members in groups.items():
            data.append({"case":file.stem,"model":owner,"sha256":hashlib.sha256(text.encode()).hexdigest(),
                         "text":text,"conditions":members})
    with args.output.open("x") as f:
        json.dump(data,f,ensure_ascii=False,indent=2)
        f.write("\n")
    args.output.chmod(0o600)
