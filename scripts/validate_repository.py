"""Verify catalog, scientific records, public-content boundary and release integrity."""
import json
from public_checks import validate

if __name__ == '__main__':
    print(json.dumps(validate(), indent=2))
