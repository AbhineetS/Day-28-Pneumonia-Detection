from pathlib import Path
import re, sys
p = Path("src/train_pneumonia.py")
if not p.exists():
    print("ERROR: src/train_pneumonia.py not found"); sys.exit(1)
text = p.read_text()

old_exact = "tf.keras.backend.set_value(model.optimizer.learning_rate, args.learning_rate)"
if old_exact in text:
    new = (
        "# safely set optimizer learning rate (coerce and prefer assign)\n"
        "try:\n"
        "    lr_val = float(args.learning_rate)\n"
        "except Exception:\n"
        "    lr_val = args.learning_rate\n"
        "try:\n"
        "    if hasattr(model.optimizer.learning_rate, 'assign'):\n"
        "        model.optimizer.learning_rate.assign(lr_val)\n"
        "    else:\n"
        "        tf.keras.backend.set_value(model.optimizer.learning_rate, float(lr_val))\n"
        "except Exception:\n"
        "    tf.keras.backend.set_value(model.optimizer.learning_rate, float(lr_val))\n"
    )
    text = text.replace(old_exact, new)
    p.write_text(text)
    print("Patched src/train_pneumonia.py — backup at src/train_pneumonia.py.bak")
else:
    # no exact match — try to show context lines to help debugging
    print("Pattern not found. Showing context lines that mention learning_rate or args.learning_rate:\\n")
    for i, line in enumerate(text.splitlines(), 1):
        if "learning_rate" in line or "args.learning_rate" in line:
            start = max(0, i-6)
            end = min(len(text.splitlines()), i+6)
            block = text.splitlines()[start:end]
            for j,l in enumerate(block, start+1):
                print(f"{j}: {l}")
            break
