import datetime
import hashlib
import json
import pathlib
import subprocess
import sys

REG = pathlib.Path("models/registry.json")

def register(name, note=""):
    metrics = json.load(open(f"models/{name}_metrics.json"))
    weights_hash = hashlib.sha256(open(f"models/{name}.pt", "rb").read()).hexdigest()[:12]
    commit = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True).strip()
    reg = json.loads(REG.read_text()) if REG.exists() else []
    version = sum(e["model"] == name for e in reg) + 1
    reg.append({"model": name, "version": f"v{version}", "registered": datetime.date.today().isoformat(),
                "git_commit": commit, "weights_sha256": weights_hash, "metrics": metrics, "note":note})
    REG.write_text(json.dumps(reg, indent=2))
    print(f"registered {name} v{version} (weights {weights_hash}, commit {commit})")
    
    
if __name__ == "__main__":
    register(sys.argv[1], " ".join(sys.argv[2:]))    