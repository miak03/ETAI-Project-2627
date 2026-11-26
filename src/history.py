"""Purchase history of one customer, for the client lookup and the dashboard (one place for both).

The history is built from every purchase row we have for the customer (train.csv and test.csv), cleaned like the model
inputs, sorted by date, and shows feature columns only (never the labels). A customer with earlier purchases gets a summary and a
purchase list; a new customer gets one line, except for a high-volume first purchase, which also gets its details, how similar
first-time buyers of the training data behaved, and the model's reasons.
"""
import numpy as np
import pandas as pd

from src.data import classification_xy, load_data, load_scoring_data, load_training_data

TABLE_COLUMNS = ["ID", "customer_id", "date", "gross", "discount", "payment_type", "region"]
SHOWN = {"date": "date", "gross": "gross amount", "discount": "discount", "payment_type": "payment type", "region": "region"}
DEFAULTS = {"high_volume_first_purchase_quantile": 0.90, "min_similar_group": 30, "default_last_n": 10}


def settings(config: dict) -> dict:
    return {**DEFAULTS, **config.get("history", {})}


# --------------------------------------------------------------------------------------------------
# The table of all purchases on file
# --------------------------------------------------------------------------------------------------

def purchase_table(rows: pd.DataFrame, config: dict) -> pd.DataFrame:
    """Standard columns from cleaned (and customer-table-joined) purchase rows."""
    data = config["data"]
    discount = rows[["Total Desc_ Global", "Total Desc_ Linha"]].sum(axis=1, min_count=1)
    return pd.DataFrame({"ID": rows[data["id_column"]].to_numpy(), "customer_id": rows[data["customer_column"]].to_numpy(),
                         "date": pd.to_datetime(rows[data["date_column"]]).to_numpy(), "gross": rows["Total Bruto"].to_numpy(),
                         "discount": discount.to_numpy(), "payment_type": rows["payment_type"].to_numpy(),
                         "region": rows["commercial_region"].to_numpy()})


def load_history_table(config: dict) -> pd.DataFrame:
    """Every purchase of train.csv and test.csv (cleaned, features only), sorted by date."""
    train, _ = load_training_data(config)
    test = load_scoring_data(load_data(config["data"]["test_path"]), config)
    table = pd.concat([purchase_table(train, config), purchase_table(test, config)], ignore_index=True)
    return table.sort_values(["date", "ID"], kind="stable").reset_index(drop=True)


def first_time_buyers(config: dict) -> pd.DataFrame:
    """First purchases of the training data (no earlier purchase) with their outcome: amount, region, returned, spend."""
    train, _ = load_training_data(config)
    X, y, _ = classification_xy(train, config)
    first = (X["prior_purchase_count"] == 0).to_numpy()
    spend = train[config["regression"]["target"]].reindex(X.index)
    return pd.DataFrame({"gross": X["Total Bruto"].to_numpy()[first], "region": train["commercial_region"].reindex(X.index).to_numpy()[first],
                         "returned": y.to_numpy()[first], "spend": spend.to_numpy()[first]})


# --------------------------------------------------------------------------------------------------
# One customer
# --------------------------------------------------------------------------------------------------

def customer_history(table: pd.DataFrame, customer_id, before=None, exclude_id=None) -> pd.DataFrame:
    """The customer's purchases on file, oldest first; only those before `before` and without the purchase `exclude_id`."""
    mine = table[table["customer_id"] == customer_id]
    if before is not None and not pd.isna(before):
        mine = mine[mine["date"] < pd.Timestamp(before)]
    if exclude_id is not None and not pd.isna(exclude_id):
        mine = mine[mine["ID"] != exclude_id]
    return mine.sort_values(["date", "ID"], kind="stable").reset_index(drop=True)


def summarize(history: pd.DataFrame) -> dict:
    """Number of purchases, total gross amount and discount, average gap between purchases (days), first and last date."""
    dates = history["date"].sort_values()
    gaps = dates.diff().dt.days.dropna()
    return {"purchases": int(len(history)), "total_gross": float(history["gross"].sum()), "total_discount": float(history["discount"].sum()),
            "mean_gap_days": float(gaps.mean()) if len(gaps) else None,
            "first": dates.iloc[0] if len(dates) else None, "last": dates.iloc[-1] if len(dates) else None}


def select_purchases(history: pd.DataFrame, last_n=None, since_year=None, start=None, end=None) -> pd.DataFrame:
    """The purchases to list: from `since_year` on / inside [start, end], then the last `last_n` (None = all)."""
    shown = history
    if since_year is not None:
        shown = shown[shown["date"] >= pd.Timestamp(year=int(since_year), month=1, day=1)]
    if start is not None:
        shown = shown[shown["date"] >= pd.Timestamp(start)]
    if end is not None:
        shown = shown[shown["date"] <= pd.Timestamp(end) + pd.Timedelta(days=1) - pd.Timedelta(seconds=1)]
    return shown.tail(last_n) if last_n else shown


def amount_quartile(firsts: pd.DataFrame, gross: float) -> int:
    """0..3: the quartile of a first-purchase amount among the first purchases of the training data."""
    edges = firsts["gross"].quantile([0.25, 0.5, 0.75]).to_numpy()
    return int(np.searchsorted(edges, gross, side="right"))


def is_high_volume(firsts: pd.DataFrame, gross: float, quantile: float) -> bool:
    """True when the amount is in the top (1 - quantile) share of the first-purchase amounts of the training data."""
    return bool(pd.notna(gross) and gross >= firsts["gross"].quantile(quantile))


def similar_first_buyers(firsts: pd.DataFrame, region, gross: float, min_group: int) -> dict:
    """First-time buyers like this one: same region AND same amount quartile; if fewer than `min_group`, the same quartile
    in any region, then all first-time buyers. Returns the group used, its size, the share who returned and the median spend."""
    quartile_of = np.searchsorted(firsts["gross"].quantile([0.25, 0.5, 0.75]).to_numpy(), firsts["gross"], side="right")
    q = amount_quartile(firsts, gross)
    candidates = []
    if pd.notna(region):
        candidates.append((f"first-time buyers in the same region and the same amount quartile (Q{q + 1})", (firsts["region"] == region).to_numpy() & (quartile_of == q)))
    candidates.append((f"all first-time buyers in the same amount quartile (Q{q + 1})", quartile_of == q))
    candidates.append(("all first-time buyers", np.ones(len(firsts), dtype=bool)))
    for position, (label, mask) in enumerate(candidates):
        if mask.sum() >= min_group or position == len(candidates) - 1:
            group = firsts[mask]
            returners = group[group["returned"] == 1]["spend"].dropna()
            return {"group": label, "size": int(len(group)), "returned_pct": float(group["returned"].mean() * 100) if len(group) else None,
                    "median_spend": float(returners.median()) if len(returners) else None, "fell_back": position > 0,
                    "min_group": min_group, "tried": [(l, int(m.sum())) for l, m in candidates[:position + 1]]}


def describe(table: pd.DataFrame, firsts: pd.DataFrame, purchase: dict, cfg: dict) -> dict:
    """Everything shown about a customer's history for one purchase.

    kind "known": earlier purchases on file -> summary + history; "new": none and none recorded -> one line, plus the extra block when
    the first purchase is high-volume; "recorded_only": the customer record counts earlier purchases but none is on file.
    """
    earlier = customer_history(table, purchase["customer_id"], before=purchase.get("date"), exclude_id=purchase.get("ID"))
    recorded = purchase.get("prior_purchase_count")
    out = {"history": earlier, "purchase": purchase, "recorded_prior": None if pd.isna(recorded) else int(recorded)}
    if len(earlier):
        return {**out, "kind": "known", "summary": summarize(earlier)}
    if pd.notna(recorded) and recorded > 0:
        return {**out, "kind": "recorded_only"}
    out["kind"] = "new"
    out["quantile"] = cfg["high_volume_first_purchase_quantile"]
    out["high_volume"] = is_high_volume(firsts, purchase.get("gross"), cfg["high_volume_first_purchase_quantile"])
    if out["high_volume"]:
        out["threshold_amount"] = float(firsts["gross"].quantile(cfg["high_volume_first_purchase_quantile"]))
        out["similar"] = similar_first_buyers(firsts, purchase.get("region"), purchase["gross"], cfg["min_similar_group"])
    return out


def purchase_from_row(row: pd.Series, config: dict) -> dict:
    """The purchase dict `describe` needs, from one cleaned + joined purchase row."""
    data = config["data"]
    discount = pd.Series([row.get("Total Desc_ Global"), row.get("Total Desc_ Linha")], dtype=float).sum(min_count=1)
    return {"ID": row.get(data["id_column"]), "customer_id": row.get(data["customer_column"]), "date": pd.to_datetime(row.get(data["date_column"])),
            "gross": row.get("Total Bruto"), "discount": discount, "payment_type": row.get("payment_type"),
            "region": row.get("commercial_region"), "prior_purchase_count": row.get("prior_purchase_count")}


# --------------------------------------------------------------------------------------------------
# Text for the terminal
# --------------------------------------------------------------------------------------------------

def _money(v) -> str:
    return "missing" if pd.isna(v) else f"{v:,.2f} EUR"


def _day(v) -> str:
    return "unknown" if v is None or pd.isna(v) else pd.Timestamp(v).strftime("%Y-%m-%d")


def purchase_list_text(shown: pd.DataFrame) -> str:
    view = shown.assign(date=shown["date"].dt.strftime("%Y-%m-%d"), gross=shown["gross"].map(lambda v: "missing" if pd.isna(v) else f"{v:,.2f}"),
                        discount=shown["discount"].map(lambda v: "-" if pd.isna(v) else f"{v:,.2f}"),
                        payment_type=shown["payment_type"].fillna("missing"), region=shown["region"].fillna("missing"))[list(SHOWN)]
    return view.rename(columns=SHOWN).to_string(index=False)


def new_customer_lines(desc: dict, reason_lines: list | None = None) -> list:
    """The one line for a new customer, and for a high-volume first purchase the extra block (details, similar buyers, reasons)."""
    if not desc.get("high_volume"):
        return ["First purchase, no history."]
    p, s = desc["purchase"], desc["similar"]
    lines = ["First purchase, no history. HIGH-VOLUME first purchase (amount in the top "
             f"{(1 - desc['quantile']) * 100:.0f}% of first purchases, >= {desc['threshold_amount']:,.2f} EUR):",
             f"  this purchase: {_day(p.get('date'))}, gross {_money(p.get('gross'))}, discount {_money(p.get('discount'))}, "
             f"payment {p.get('payment_type') if pd.notna(p.get('payment_type')) else 'missing'}, region {p.get('region') if pd.notna(p.get('region')) else 'missing'}"]
    note = "" if not s["fell_back"] else (f"  [fallback: fewer than {s['min_group']} customers in " + ", then in ".join(
        f"{l.replace('first-time buyers in the ', '').replace('all first-time buyers in the ', '')} ({n})" for l, n in s["tried"][:-1]) + "]")
    spend = "n/a" if s["median_spend"] is None else f"{s['median_spend']:,.2f} EUR"
    lines += [f"  similar first-time buyers in the training data: {s['group']}, {s['size']} customers{note}",
              f"    {s['returned_pct']:.1f}% returned within 90 days; median spend of those who returned: {spend}"]
    if reason_lines:
        lines += ["  why the model says what it says (top reasons):"] + [f"    {r}" for r in reason_lines]
    return lines


def history_lines(desc: dict, last_n=None, since_year=None, reason_lines: list | None = None) -> list:
    """The whole history block for the terminal."""
    if desc["kind"] == "new":
        return new_customer_lines(desc, reason_lines)
    if desc["kind"] == "recorded_only":
        return [f"No earlier purchase of this customer is in our files, but the customer record counts {desc['recorded_prior']} earlier purchases."]
    s = desc["summary"]
    gap = "n/a (one purchase)" if s["mean_gap_days"] is None else f"{s['mean_gap_days']:.1f} days"
    lines = [f"{s['purchases']} purchases on file"
             + (f" (the customer record counts {desc['recorded_prior']} earlier purchases)" if desc["recorded_prior"] not in (None, s["purchases"]) else "")
             + f", total gross {_money(s['total_gross'])}, total discount {_money(s['total_discount'])}",
             f"average gap between purchases {gap}; first purchase {_day(s['first'])}, last purchase {_day(s['last'])}"]
    shown = select_purchases(desc["history"], last_n=last_n, since_year=since_year)
    what = "all" if last_n is None and since_year is None else (f"since {since_year}" if since_year else f"last {len(shown)}")
    if since_year and last_n:
        what = f"last {len(shown)} since {since_year}"
    lines.append(f"Purchases ({what}: {len(shown)} of {s['purchases']}; --history all or --since YEAR show others):")
    lines += ["  " + l for l in purchase_list_text(shown).splitlines()] if len(shown) else ["  (none in this period)"]
    return lines
