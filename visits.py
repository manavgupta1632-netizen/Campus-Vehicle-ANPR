"""Reconstruct visits from confirmed readings in local calendar time."""

from datetime import timedelta, datetime
import csv
import io

import database


def build_report(events, as_of, days=1):
    """Pair across period boundaries. Attribute completed stays to their exit day."""
    if days not in (1, 7):
        raise ValueError("Use one or seven days")
    as_of = as_of.astimezone()
    start = as_of.date() - timedelta(days=days - 1)
    daily = {start + timedelta(days=i): dict(Entries=0, Exits=0, Visits=0,
             Overnight=0, Repeated=0, Unmatched=0, Minutes=0.0) for i in range(days)}
    hourly = [dict(Hour=f"{h:02}:00", Entries=0, Exits=0) for h in range(24)]
    active, completed, issues = {}, [], []
    ordered = sorted(
        (datetime.fromisoformat(e["event_time"]).astimezone(), e["event_id"], e)
        for e in events if e["review_status"] == "confirmed"
        and e["plate_number"] not in ("", "UNREADABLE")
    )
    for when, _, event in ordered:
        if when > as_of:
            break
        plate = event["plate_number"]
        arrival = event["event_type"] == "ENTRY"
        row = daily.get(when.date())
        if row is not None:
            key = "Entries" if arrival else "Exits"
            row[key] += 1
            hourly[when.hour][key] += 1
            if arrival == (plate in active):
                row["Repeated" if arrival else "Unmatched"] += 1
                issues.append({"Plate": plate, "When": when.isoformat(timespec="seconds"),
                               "Issue": "Repeated entry" if arrival else "Exit without entry",
                               "Event": event["event_id"]})
        if arrival:
            active[plate] = (when, event["camera_id"])
        else:
            previous = active.pop(plate, None)
            if previous and row is not None:
                entered, gate = previous
                duration = when - entered
                overnight = entered.date() < when.date()
                row["Visits"] += 1
                row["Minutes"] += duration.total_seconds() / 60
                row["Overnight"] += int(overnight)
                completed.append({"Plate": plate, "Entry gate": gate,
                                  "Entry": entered.strftime("%d %b %Y %H:%M:%S"),
                                  "Exit": when.strftime("%d %b %Y %H:%M:%S"),
                                  "Exit gate": event["camera_id"], "Duration": str(duration),
                                  "Overnight": overnight})
    open_visits = [
        {"Plate": plate, "Gate": gate, "Entered": when.strftime("%d %b %Y %H:%M:%S"),
         "Elapsed": str(as_of - when).split(".")[0], "Overnight": when.date() < as_of.date()}
        for plate, (when, gate) in sorted(active.items(), key=lambda item: item[1][0])
    ]
    total_minutes = sum(r["Minutes"] for r in daily.values())
    summary = []
    for day, row in daily.items():
        minutes = row.pop("Minutes")
        summary.append({"Date": day.isoformat(), **row,
                        "Mean minutes": round(minutes / row["Visits"], 1) if row["Visits"] else None})
    peak = max(r["Entries"] + r["Exits"] for r in hourly)
    return dict(daily=summary, hourly=hourly, active=open_visits, completed=completed[::-1],
                issues=issues[::-1], mean_minutes=round(total_minutes / len(completed), 1) if completed else None,
                peaks=[r["Hour"] for r in hourly if peak and r["Entries"] + r["Exits"] == peak],
                peak_count=peak)


def load_report(as_of, days, db_path=None):
    database.initialize_database(db_path)
    with database.get_connection(db_path) as conn:
        rows = conn.execute("""
            SELECT event_id, event_time, event_type, plate_number, camera_id, review_status
            FROM vehicle_events WHERE review_status = 'confirmed'
        """)
        return build_report(rows, as_of, days)


def export_summary(report):
    """Only export the fixed daily aggregates, never individual visit details."""
    fields = ["Date", "Entries", "Exits", "Visits", "Overnight", "Repeated", "Unmatched", "Mean minutes"]
    output = io.StringIO()
    writer = csv.DictWriter(output, fieldnames=fields, extrasaction="ignore")
    writer.writeheader()
    writer.writerows(report["daily"])
    return output.getvalue()
