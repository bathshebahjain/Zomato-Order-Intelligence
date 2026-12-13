import pandas as pd
import numpy as np

from src.cleaning import load_orders, clean_orders
if __name__ == "__main__":
    print("Part A - Data Foundation and Statistical Audit")

    orders = load_orders()
    print("Raw dataset loaded:", len(orders), "rows")

    cleaned_orders, audit_log = clean_orders(orders)
    print("Cleaned dataset:", len(cleaned_orders), "rows")
    with open("reports/partA_data_audit.md", "w", encoding="utf-8") as file:
        file.write("# Part A Data Audit\n\n")
        file.write("| Cleaning Step | Rows Remaining | Missing Values |\n")
        file.write("|---|---:|---:|\n")

        for entry in audit_log:
            file.write(
                f"| {entry['step']} | {entry['rows']} | {entry['missing_values']} |\n"
            )

print("Audit report saved successfully!")