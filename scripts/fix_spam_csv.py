import os
import re
import csv
import argparse
import shutil


def fix_csv(input_path: str):
    input_path = os.path.abspath(input_path)
    if not os.path.exists(input_path):
        raise FileNotFoundError(f"Input file not found: {input_path}")

    backup_path = input_path + ".bak"
    tmp_path = input_path + ".tmp"

    # Create backup
    shutil.copyfile(input_path, backup_path)

    # Patterns and helpers
    def parse_line(line: str):
        s = line.rstrip("\r\n")
        if not s.strip():
            return None
        # Skip header variants
        if s.strip().lower().startswith("type,"):
            return None
        # Normalize leading whitespace
        s = s.lstrip()

        # Identify type
        lower = s.lower()
        if lower.startswith("ham"):
            typ = "ham"
            idx_start = 3
        elif lower.startswith("spam"):
            typ = "spam"
            idx_start = 4
        else:
            # Unrecognized line format
            return None

        # Find first delimiter after type token
        rest = s[idx_start:]
        # Accept comma, tab, or semicolon as delimiter
        m = re.match(r"^[\s]*([,;\t])\s*(.*)$", rest)
        if m:
            message = m.group(2)
        else:
            # If no delimiter, treat the remainder as message
            message = rest.strip()

        return typ, message

    total = 0
    written = 0
    skipped = 0

    # Read and write
    with open(input_path, "r", encoding="utf-8-sig", errors="replace") as rf, \
         open(tmp_path, "w", encoding="utf-8", newline="") as wf:
        writer = csv.writer(wf, quoting=csv.QUOTE_MINIMAL)
        writer.writerow(["Type", "Message"])
        for line in rf:
            total += 1
            parsed = parse_line(line)
            if not parsed:
                skipped += 1
                continue
            typ, msg = parsed
            # Clean up message: strip surrounding whitespace
            msg = msg.strip()
            # Preserve content; csv.writer will quote/escape as needed
            writer.writerow([typ, msg])
            written += 1

    # Replace original with fixed file
    os.replace(tmp_path, input_path)

    return {
        "input": input_path,
        "backup": backup_path,
        "processed_lines": total,
        "written_rows": written,
        "skipped_lines": skipped,
    }


def main():
    parser = argparse.ArgumentParser(description="Fix malformed spam.csv to proper CSV")
    parser.add_argument("--input", default=os.path.join(os.getcwd(), "spam.csv"), help="Path to input CSV file")
    args = parser.parse_args()
    stats = fix_csv(args.input)
    print("CSV fix complete:")
    for k, v in stats.items():
        print(f" - {k}: {v}")


if __name__ == "__main__":
    main()
