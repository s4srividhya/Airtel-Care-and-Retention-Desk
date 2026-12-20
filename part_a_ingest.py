"""Part A, Task 2: fetch every ticket from the paginated, rate-limited service."""
import json
import os
import time

import requests

from mock_api import MockTicketAPI

MAX_FAILURES = 5


def check_status(response):
    """Stop at once on errors that a retry cannot fix."""
    if response.status_code in (400, 401):
        raise RuntimeError(f"Request failed with status {response.status_code}")


def fetch_all(api, per_page=50, sleep=time.sleep):
    """Return (rows, stats): unique tickets, and a count of everything that happened."""
    token = os.environ.get("CARE_API_TOKEN", "demo-key")
    headers = {"Authorization": "Bearer " + token}

    raw_rows = []
    stats = {"api_calls": 0, "pages_with_data": 0, "rate_limited_429": 0,
             "timeouts": 0, "simulated_wait_seconds": 0}
    page = 1
    failures = 0  # failures in a row on the current page

    while True:
        stats["api_calls"] += 1
        wait = None  # stays None when the call succeeds

        try:
            response = api.get(page=page, per_page=per_page, headers=headers)
        except requests.exceptions.Timeout:
            stats["timeouts"] += 1
            wait = 2 ** failures  # 1, 2, 4, 8
        else:
            check_status(response)
            if response.status_code == 429:
                stats["rate_limited_429"] += 1
                retry_after = response.headers.get("Retry-After")
                wait = int(retry_after) if retry_after is not None else 2 ** failures

        if wait is not None:  # the call failed: wait, then ask for the same page
            failures += 1
            if failures == MAX_FAILURES:
                raise RuntimeError(f"Page {page} failed {MAX_FAILURES} times in a row")
            sleep(wait)
            stats["simulated_wait_seconds"] += wait
            continue

        tickets = response.json()
        if not tickets:  # empty page: nothing left to fetch
            break

        raw_rows.extend(tickets)
        stats["pages_with_data"] += 1
        failures = 0
        page += 1

    rows = []
    seen = set()
    for ticket in raw_rows:  # keep the first copy of each ticket_id
        if ticket["ticket_id"] not in seen:
            seen.add(ticket["ticket_id"])
            rows.append(ticket)

    stats["raw_rows_fetched"] = len(raw_rows)
    stats["unique_tickets"] = len(rows)
    stats["duplicates_removed"] = len(raw_rows) - len(rows)
    return rows, stats


def auth_failure_demo():
    """Call the service once without the header; return (status, retried)."""
    api = MockTicketAPI()
    response = api.get()
    try:
        check_status(response)
    except RuntimeError:
        pass  # expected: our own error handling refused to go on
    return response.status_code, api.calls > 1


def main():
    rows, stats = fetch_all(MockTicketAPI(), sleep=lambda s: None)
    status, retried = auth_failure_demo()

    report = {
        "raw_rows_fetched": stats["raw_rows_fetched"],
        "unique_tickets": stats["unique_tickets"],
        "duplicates_removed": stats["duplicates_removed"],
        "api_calls": stats["api_calls"],
        "pages_with_data": stats["pages_with_data"],
        "rate_limited_429": stats["rate_limited_429"],
        "timeouts": stats["timeouts"],
        "simulated_wait_seconds": stats["simulated_wait_seconds"],
        "auth_failure_status": status,
        "auth_failure_retried": retried,
    }
    os.makedirs("outputs", exist_ok=True)
    with open("outputs/ingest_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()