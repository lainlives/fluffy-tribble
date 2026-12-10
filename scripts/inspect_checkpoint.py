#!/usr/bin/env python3
"""Dump state-dict structure of DeepFilterNet checkpoints (templated keys)."""
import argparse, collections, re, sys


def load_any(path):
    if path.endswith(".safetensors"):
        from safetensors.torch import load_file
        return load_file(path)
    import torch
    return torch.load(path, map_location="cpu", weights_only=False)


def find_state_dict(obj, depth=0):
    import torch
    if isinstance(obj, dict):
        if obj and all(hasattr(v, "shape") for v in obj.values()):
            return obj
        for key in ("state_dict", "model", "model_state_dict"):
            if key in obj and isinstance(obj[key], dict):
            
                found = find_state_dict(obj[key], depth + 1)
                if found is not None:
                    return found
        return None
    if hasattr(obj, "state_dict"):
        return obj.state_dict()
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoints", nargs="+")
    ap.add_argument("--shapes", action="store_true", help="print shapes for each templated key")
    args = ap.parse_args()
    for path in args.checkpoints:
        obj = load_any(path)
        sd = find_state_dict(obj)
        print(f"== {path}  (loaded {type(obj).__name__})")
        if sd is None:
            print("  !! could not locate a state dict")
            continue
        templ = collections.OrderedDict()
        for k, v in sd.items():
            if not hasattr(v, "shape"):
                print(f"  non-tensor: {k} = {v!r}")
                continue
            t = re.sub(r"\.\d+\.", ".#.", k)
            templ.setdefault(t, []).append((k, tuple(v.shape), str(v.dtype).replace("torch.", "")))
        n_params = sum(int(__import__("math").prod(s)) for _, s, _ in (x for v in templ.values() for x in v))
        print(f"  tensors={sum(len(v) for v in templ.values())} params={n_params:,} templates={len(templ)}")
        for t, items in templ.items():
            if args.shapes or len(items) == 1:
                for k, s, d in items:
                    print(f"   {d:8s} {str(s):24s} {k}")
            else:
                print(f"   x{len(items):<3d} {str(items[0][1]):24s} {t}")


if __name__ == "__main__":
    main()