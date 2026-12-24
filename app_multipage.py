"""PhishGuard: Streamlit interface for the existing phishing URL classifiers.
Place beside phishing_url_model.pkl and random_forest_model.pkl.
No model training, DNS resolution, or URL visits are performed by the app.
"""
import csv
import io
import ipaddress
import re
from datetime import datetime, timezone, timedelta
from html import escape
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit

import joblib
import pandas as pd
import streamlit as st

# Change this to the name already used on your original website.
DEVELOPER_NAME = "Moe Chal Chal"
MODEL_PATH = Path(__file__).resolve().with_name("phishing_url_model.pkl")
# The evaluation counts reported for the final notebook in this conversation.
# Update these if you retrain or evaluate using another test set.
TP, FN, FP, TN = 19940, 164, 1, 26969
TOTAL = TP + FN + FP + TN
ACCURACY = (TP + TN) / TOTAL
PRECISION = TP / (TP + FP)
RECALL = TP / (TP + FN)
F1 = 2 * PRECISION * RECALL / (PRECISION + RECALL)
PAGES = {"Home": "🏠", "URL Scanner": "🔍", "Scan History": "🕒", "Model Performance": "📊", "Safety Tips": "🛡️", "Feedback": "💬", "About": "ℹ️"}

st.set_page_config(page_title="PhishGuard | URL Detection", page_icon="🛡️", layout="wide", initial_sidebar_state="expanded")
st.markdown("""
<style>
.stApp {background:#fff5f9; color:#500724;}
[data-testid="stAppViewContainer"] {background:#fff5f9;}
[data-testid="stHeader"] {background:rgba(255,245,249,.96);}
[data-testid="stToolbar"] svg, [data-testid="stHeader"] svg {color:#831843;}
[data-testid="stSidebar"] {background:#fce7f3; border-right:1px solid #f3b9d1;}
.stApp h1,.stApp h2,.stApp h3,.stApp h4,.stApp p,.stApp label {color:#500724;}
.stApp [data-testid="stCaptionContainer"] p {color:#79536a;}
[data-testid="stSidebar"] [role="radiogroup"] {gap:7px;}
[data-testid="stSidebar"] [role="radiogroup"] label {padding:8px 10px;border-radius:9px;background:#fff5f9;}
[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) {background:#be185d;}
[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) p {color:white !important;font-weight:700;}
[data-testid="stSidebar"] [role="radiogroup"] label p {color:#831843;font-size:15px;}
.stTextInput input,.stTextArea textarea {background:white !important;color:#500724 !important;}
.stTextInput input::placeholder,.stTextArea textarea::placeholder {color:#98677d !important;}
[data-baseweb="input"],[data-baseweb="textarea"],[data-baseweb="select"] > div {background:white !important;color:#500724 !important;border-color:#f3b9d1 !important;}
[data-baseweb="select"] span,[data-baseweb="select"] svg {color:#500724 !important;}
[data-baseweb="popover"] [role="listbox"] {background:white !important;color:#500724 !important;}
[data-baseweb="popover"] [role="option"] {background:white;color:#500724;}
.stButton > button,.stDownloadButton > button,[data-testid="stFormSubmitButton"] button {background:#be185d;color:white;border:1px solid #be185d;border-radius:10px;min-height:43px;font-weight:700;}
.stButton > button p,.stDownloadButton > button p,[data-testid="stFormSubmitButton"] button p {color:white !important;}
.stButton > button:hover,.stDownloadButton > button:hover,[data-testid="stFormSubmitButton"] button:hover {background:#9d174d;color:white;border-color:#9d174d;}
.stButton > button:disabled,.stDownloadButton > button:disabled {opacity:.5;}
[data-testid="stAlert"] {background:#fff0d4;}
[data-testid="stAlert"] p {color:#632e0c !important;}
[data-testid="stMetric"] {background:white;border:1px solid #f3c7db;padding:16px;border-radius:14px;}
[data-testid="stMetricValue"] {color:#831843;}
[data-testid="stMetricLabel"] {color:#500724;}
[data-testid="stForm"] {border:1px solid #f3c7db;border-radius:14px;background:#fffafd;}
.block-container {max-width:1160px;padding-top:3rem;padding-bottom:2rem;}
.pg-brand {background:#831843;color:white;border-radius:14px;padding:18px 22px;margin-bottom:22px;}
.pg-brand strong {font-size:25px;letter-spacing:-.5px;}
.pg-brand small {color:#fbcfe8;display:block;margin-top:3px;}
.pg-hero {background:linear-gradient(125deg,#831843,#be185d);padding:34px 30px;border-radius:20px;color:white;box-shadow:0 9px 30px #83184318;margin-bottom:15px;}
.pg-hero h1 {color:white !important;font-size:clamp(29px,4vw,48px);margin:8px 0 10px;line-height:1.15;}
.pg-hero p {color:#fce7f3 !important;font-size:17px;max-width:600px;}
.pg-eyebrow {color:#fbcfe8;font-size:13px;letter-spacing:1.4px;font-weight:bold;}
.pg-card {background:white;border:1px solid #f3c7db;border-radius:14px;padding:18px;margin:6px 0 10px;}
.pg-card b {color:#831843;font-size:17px;}
.pg-muted {color:#79536a;font-size:13px;}
.pg-warning {background:#fee2e2;border:2px solid #dc2626;border-radius:16px;padding:23px;text-align:center;margin:14px 0;}
.pg-warning .big {font-size:clamp(32px,5vw,48px);font-weight:850;color:#991b1b;line-height:1.2;}
.pg-warning .sub {font-size:22px;font-weight:750;color:#991b1b;margin:9px 0;}
.pg-warning .body {color:#7f1d1d;font-size:15px;}
.pg-ok {background:#dcfce7;border:1px solid #86efac;border-radius:14px;padding:22px;text-align:center;color:#166534;margin:14px 0;}
.pg-ok strong {font-size:23px;}
.pg-http {background:#fef3c7;border:1px solid #f59e0b;border-radius:12px;padding:16px;color:#92400e;margin:12px 0;}
.pg-http strong {font-size:18px;}
.pg-record {background:white;border:1px solid #f3c7db;border-radius:12px;padding:14px 16px;margin:8px 0;overflow-wrap:anywhere;}
.pg-record .url {font-size:15px;font-weight:650;color:#500724;margin-bottom:9px;}
.pg-record .time {color:#79536a;font-size:12px;}
.pg-tag {display:inline-block;font-size:12px;font-weight:700;border-radius:20px;padding:4px 10px;margin-right:7px;margin-bottom:5px;}
.pg-chart {display:grid;grid-template-columns:minmax(72px,1fr) repeat(2,minmax(75px,1fr));gap:5px;max-width:650px;margin:10px auto;align-items:stretch;}
.pg-chart div {padding:13px 6px;text-align:center;border-radius:8px;display:flex;align-items:center;justify-content:center;font-size:14px;}
.pg-chart .axis {color:#831843;font-weight:700;}
.pg-chart .hit {background:#be185d;color:white;font-size:23px;font-weight:750;min-height:95px;}
.pg-chart .miss {background:#fce7f3;color:#831843;font-size:23px;font-weight:750;min-height:95px;}
.pg-scoretrack {background:#f3c7db;border-radius:20px;height:10px;overflow:hidden;margin:9px 0;}
.pg-scorefill {height:10px;border-radius:20px;background:#be185d;}
.pg-footer {text-align:center;font-size:12px;color:#79536a;border-top:1px solid #f3c7db;margin-top:30px;padding:18px 0;}
[data-testid="stFileUploaderDropzone"] {background:#fffafd;border:1px dashed #e8a7c2;border-radius:12px;}
[data-testid="stFileUploaderDropzone"] small,[data-testid="stFileUploaderDropzone"] span {color:#79536a;}
[data-testid="stTabs"] button[role="tab"] {color:#831843;font-weight:650;}
</style>
""", unsafe_allow_html=True)


def html(content):
    st.markdown(content, unsafe_allow_html=True)


@st.cache_resource
def load_model(path, mtime):
    # Only load the trusted model file you created locally. Pickle is executable.
    return joblib.load(path)


def validate_url(raw):
    """Check syntax only, without visiting the address or resolving DNS."""
    raw = raw.strip()
    if not raw:
        raise ValueError("Please enter a website URL.")
    if len(raw) > 8192:
        raise ValueError("URL is too long. Maximum: 8,192 characters.")
    if any(c.isspace() or ord(c) < 32 or ord(c) == 127 for c in raw):
        raise ValueError("A URL must not contain spaces or control characters.")
    try:
        p = urlsplit(raw)
        host = p.hostname
        port = p.port
    except ValueError:
        raise ValueError("Please enter a valid website address.") from None
    if p.scheme.lower() not in ("http", "https") or not host:
        raise ValueError("Enter a full URL beginning with http:// or https://.")
    if "\\" in p.netloc:
        raise ValueError("The website address contains an invalid character.")
    try:
        ipaddress.ip_address(host)
    except ValueError:
        try:
            labels = host.rstrip(".").encode("idna").decode("ascii").split(".")
        except UnicodeError:
            raise ValueError("The website address is invalid.") from None
        if len(labels) < 2 or len(host) > 253 or any(not re.fullmatch(r"[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?", x) for x in labels):
            raise ValueError("Enter a valid domain name or IP address.")
    # Store only origin, not private path, query, fragment, or login credentials.
    shown_host = f"[{host}]" if ":" in host else host
    origin = urlunsplit((p.scheme.lower(), shown_host + (f":{port}" if port is not None else ""), "", "", ""))
    return raw, origin, p.scheme.lower() == "http"


def local_time():
    return datetime.now(timezone(timedelta(hours=6, minutes=30))).strftime("%d %b %Y, %I:%M:%S %p MMT")


def csv_text(records):
    if not records:
        return ""
    out = io.StringIO(newline="")
    writer = csv.DictWriter(out, fieldnames=list(dict.fromkeys(k for record in records for k in record)))
    writer.writeheader()
    for record in records:
        # Prevent spreadsheet formula interpretation of user-provided text.
        writer.writerow({k: "'" + v if isinstance(v, str) and v.lstrip().startswith(("=", "+", "-", "@")) else v for k, v in record.items()})
    return out.getvalue().encode("utf-8-sig")


for key, default in (("pg_page", "Home"), ("pg_history", []), ("pg_last", None), ("pg_feedback", []), ("pg_clear", False)):
    if key not in st.session_state:
        st.session_state[key] = default


def go_to(page):
    st.session_state.pg_page = page


def clear_history():
    st.session_state.pg_history = []
    st.session_state.pg_last = None
    st.session_state.pg_clear = False
    st.session_state.pop("pg_url", None)
    st.session_state.pop("pg_search", None)


def page_home():
    html('''<div class="pg-hero"><div class="pg-eyebrow">🛡️ CYBERSECURITY • MACHINE LEARNING</div><h1>Think Before You Click.</h1><p>Analyse suspicious website addresses before visiting them. PhishGuard uses machine learning to identify URL patterns associated with phishing.</p></div>''')
    st.button("🔍 Start URL Scan →", on_click=go_to, args=("URL Scanner",), use_container_width=True)
    a,b,c = st.columns(3)
    a.metric("Test accuracy", f"{ACCURACY:.2%}")
    b.metric("Cleaned URL records", "235,370")
    c.metric("Test URLs", f"{TOTAL:,}")
    st.caption("Reported results from the project's final notebook; not a guarantee of performance on new websites.")
    st.subheader("How it works")
    for heading, body in [("01 · Enter a URL", "Paste a full HTTP or HTTPS website address into the scanner."), ("02 · Analyse URL patterns", "The saved TF-IDF and Logistic Regression model processes the URL text."), ("03 · Review your result", "Read the model prediction and any HTTP warning before deciding what to do.")]:
        html(f'<div class="pg-card"><b>{heading}</b><br><span class="pg-muted">{body}</span></div>')


# URL Scanner helpers: no network calls, only URL text analysis.
MODEL_OPTIONS = {
    "Logistic Regression": MODEL_PATH,
    "Random Forest": Path(__file__).resolve().with_name("random_forest_model.pkl"),
}
MODEL_CHOICES = [*MODEL_OPTIONS, "Compare Both Models"]
MAX_BATCH_ROWS = 250_000
MAX_BATCH_BYTES = 100 * 1024 * 1024
BATCH_SIZE = 1000


def scanner_models(choice):
    return list(MODEL_OPTIONS) if choice == "Compare Both Models" else [choice]


def analyse_url(raw):
    """Accept full URLs or bare hostnames. Do not visit or resolve the URL."""
    raw = str(raw).strip()
    if not raw:
        raise ValueError("Please enter a website URL.")
    if len(raw) > 8192:
        raise ValueError("URL is too long. Maximum: 8,192 characters.")
    if any(c.isspace() or ord(c) < 32 or ord(c) == 127 for c in raw):
        raise ValueError("A URL must not contain spaces or control characters.")
    if "\\" in raw:
        raise ValueError("The URL contains a backslash.")
    explicit = bool(re.match(r"^[A-Za-z][A-Za-z0-9+.-]*://", raw))
    if raw.startswith("//"):
        normalized = "https:" + raw
        explicit = False
    elif explicit:
        normalized = raw
    else:
        normalized = "https://" + raw
    try:
        p = urlsplit(normalized)
        host = p.hostname
        port = p.port
    except ValueError:
        raise ValueError("Please enter a valid website address.") from None
    if p.scheme.lower() not in ("http", "https") or not host:
        raise ValueError("Enter an HTTP/HTTPS URL or a valid domain name.")
    if not explicit and (p.username is not None or p.password is not None):
        raise ValueError("Enter a complete URL if it contains user information.")

    is_ip = False
    try:
        ipaddress.ip_address(host)
        is_ip = True
        ascii_host = host
        labels = []
    except ValueError:
        try:
            ascii_host = host.rstrip(".").encode("idna").decode("ascii")
            labels = ascii_host.split(".")
        except UnicodeError:
            raise ValueError("The website address is invalid.") from None
        if len(labels) < 2 or len(ascii_host) > 253 or any(
            not re.fullmatch(r"[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?", x)
            for x in labels
        ):
            raise ValueError("Enter a valid domain name or IP address.")

    # Origins exclude login information, paths, queries and fragments.
    shown_host = f"[{host}]" if ":" in host else host
    netloc = shown_host + (f":{port}" if port is not None else "")
    origin = urlunsplit((p.scheme.lower(), netloc, "", "", "")) if explicit else netloc
    is_http = explicit and p.scheme.lower() == "http"

    indicators = []
    def flag(points, reason):
        indicators.append((points, reason))

    if is_http:
        flag(1, "Explicit HTTP URL; this scheme does not encrypt transport.")
    if is_ip:
        flag(2, "IP address used instead of a domain name.")
    if p.username is not None or p.password is not None:
        flag(3, "User-information syntax (@) in the URL can obscure the destination.")
    if any(x.lower().startswith("xn--") for x in labels):
        flag(2, "Internationalized (Punycode) domain; visually verify the domain.")
    if len(labels) >= 5:
        flag(1, "URL contains several subdomain labels.")
    if port is not None and port not in (80, 443):
        flag(1, "Non-standard port specified.")
    if len(raw) >= 100:
        flag(1, "Unusually long URL (100 or more characters).")
    if len(re.findall(r"%[0-9A-Fa-f]{2}", raw)) >= 3:
        flag(1, "Multiple percent-encoded characters in the URL.")
    if re.search(r"(?:^|[^a-z0-9])(?:login|verify|signin|password|credential|secure|update|account|wallet)(?:$|[^a-z0-9])",
                 (host + p.path).lower()):
        flag(1, "Account, login or verification-related words appear in the URL; these can also be legitimate.")
    score = sum(points for points, _ in indicators)
    level = "High" if score >= 4 else "Medium" if score >= 2 else "Low"
    reasons = [reason for _, reason in indicators] or [
        "No obvious suspicious indicators were found by the URL-text rules."
    ]
    if not explicit:
        reasons.append("Protocol not supplied; HTTPS was assumed for parsing and model input only.")
    trusted_note = (
        "The hostname matches the previously configured Pearson domain; "
        "this is a hostname match only, not a safety override."
        if host.lower().rstrip(".") == "learninghubprogress.pearson.com" else ""
    )
    return {
        "model_url": normalized, "origin": origin, "is_http": is_http,
        "assumed_protocol": not explicit, "risk_level": level,
        "risk_score": score, "reasons": reasons, "trusted_note": trusted_note
    }


def scanner_load(name):
    path = MODEL_OPTIONS[name]
    if not path.is_file():
        raise FileNotFoundError(f"Missing {path.name}")
    return load_model(str(path), path.stat().st_mtime_ns)


def label_prediction(value):
    if value == 0:
        return "Potential Phishing"
    if value == 1:
        return "Legitimate"
    raise ValueError("Unexpected model class; expected 0 or 1.")


def model_risk_reason(algorithm):
    return f"{algorithm} predicted potential phishing."


def overall_risk(analysis, predictions):
    """Conservative display policy; leave the URL indicator score unchanged."""
    flagged = [name for name, prediction in predictions.items()
               if prediction == "Potential Phishing"]
    return {
        "risk_level": "High" if flagged else analysis["risk_level"],
        "risk_score": analysis["risk_score"],
        "reasons": [model_risk_reason(name) for name in flagged] + analysis["reasons"],
    }


def show_prediction(record):
    st.subheader(record["Algorithm"])
    if record["HTTP Warning"] == "Yes":
        html('<div class="pg-http"><strong>⚠️ Insecure HTTP Connection!</strong><br>This URL explicitly uses HTTP. HTTP alone does not prove phishing.</div>')
    if record["Prediction"] == "Potential Phishing":
        html('''<div class="pg-warning"><div class="big">⚠️ WARNING!</div><div class="sub">Potential Phishing URL Detected!</div><div class="body">Do not enter passwords, bank details or personal information without independently verifying the website.</div></div>''')
    else:
        html('<div class="pg-ok"><strong>✅ Predicted Legitimate</strong><br>The selected model classified this URL as legitimate.</div>')
    # Display suspicious origins as escaped text, never as clickable links.
    html(f'<div class="pg-muted">Scanned origin: {escape(record["Website origin"])}</div>')
    if record.get("Detection note"):
        st.caption(record["Detection note"])


def show_risk(analysis):
    level = analysis["risk_level"]
    score = analysis["risk_score"]
    colors = {"Low": ("#dcfce7", "#166534"),
              "Medium": ("#fef3c7", "#92400e"),
              "High": ("#fee2e2", "#991b1b")}
    background, foreground = colors[level]
    html(f'<div class="pg-card" style="background:{background};color:{foreground};border-color:{foreground}"><strong>Overall Risk Level: {level}</strong><br>URL Indicator Score: {score}</div>')
    st.subheader("🔍 Reasons / Detected Risk Indicators")
    for reason in analysis["reasons"]:
        st.write("• " + reason)
    st.caption("Overall risk is High if any selected model predicts phishing or the URL indicator score is 4+. "
               "Otherwise Medium: 2–3 points; Low: 0–1 points. "
               "The indicator score measures URL-text rules only; it is not a probability or a model explanation. "
               "Low risk does not prove safety. No live website or certificate checks are performed.")


def page_single_scan():
    with st.form("pg_scan_form", clear_on_submit=False):
        raw = st.text_input("Enter Website URL:", placeholder="www.example.com",
                            key="pg_url", max_chars=8192)
        st.caption("Supports HTTP, HTTPS, www addresses and domain names.")
        choice = st.radio("Select Machine Learning Algorithm", MODEL_CHOICES,
                          key="pg_single_algorithm")
        submit = st.form_submit_button("🔍 Check URL", use_container_width=True)

    if submit:
        st.session_state.pg_last = None
        try:
            analysis = analyse_url(raw)
        except ValueError as exc:
            st.warning(str(exc))
        else:
            records = []
            try:
                for algorithm in scanner_models(choice):
                    classifier = scanner_load(algorithm)
                    prediction = label_prediction(classifier.predict([analysis["model_url"]])[0])
                    records.append({
                        "Website origin": analysis["origin"],
                        "HTTP Warning": "Yes" if analysis["is_http"] else "No",
                        "Prediction": prediction,
                        "Model prediction": prediction,
                        "Model score": None,
                        "Algorithm": algorithm,
                        "Risk Level": analysis["risk_level"],
                        "Risk Score": analysis["risk_score"],
                        "Reasons": "; ".join(analysis["reasons"]),
                        "Detection note": analysis["trusted_note"],
                        "Scanned at": local_time(),
                    })
                risk = overall_risk(analysis, {r["Algorithm"]: r["Prediction"] for r in records})
                for record in records:
                    record["Risk Level"] = risk["risk_level"]
                    record["Reasons"] = "; ".join(risk["reasons"])
                st.session_state.pg_history = (st.session_state.pg_history + records)[-200:]
                st.session_state.pg_last = {
                    "records": records,
                    "risk": risk
                }
            except FileNotFoundError as exc:
                st.error(str(exc) + ". Upload the model beside app_multipage.py.")
            except Exception:
                st.error("Prediction failed. Check the saved model files and scikit-learn versions.")

    last = st.session_state.pg_last
    if isinstance(last, dict) and "records" in last:
        st.divider()
        st.subheader("🤖 Machine Learning Results")
        for record in last["records"]:
            show_prediction(record)
        if len(last["records"]) == 2:
            agree = last["records"][0]["Prediction"] == last["records"][1]["Prediction"]
            st.caption("Both models agree." if agree else
                       "The models disagree. Treat the URL with caution and verify it independently.")
        show_risk(last["risk"])


def batch_actual_label(value):
    value = str(value).strip().lower()
    if value in ("0", "0.0", "phishing", "potential phishing"):
        return "Potential Phishing"
    if value in ("1", "1.0", "legitimate"):
        return "Legitimate"
    return "Unknown / missing"


def build_batch_results(source, url_column, label_column, algorithms, progress=None):
    """Analyse every uploaded row; model inputs are predicted in bounded chunks."""
    inputs = []
    valid_rows = []
    risk_levels, risk_scores, reasons, warnings = [], [], [], []
    raw_urls = source[url_column].astype(str).tolist()
    row_count = len(raw_urls)
    for i, raw in enumerate(raw_urls):
        try:
            data = analyse_url(raw)
            risk_levels.append(data["risk_level"])
            risk_scores.append(data["risk_score"])
            reasons.append("; ".join(data["reasons"]))
            warnings.append("Yes" if data["is_http"] else "No")
            inputs.append(data["model_url"])
            valid_rows.append(i)
        except ValueError as exc:
            risk_levels.append("Not assessed")
            risk_scores.append(None)
            reasons.append(str(exc))
            warnings.append("Not assessed")
        if progress is not None and (i + 1) % 1000 == 0:
            progress.progress(int(20 * (i + 1) / row_count),
                              text=f"Checking URL formats: {i + 1:,} / {row_count:,}")

    result = pd.DataFrame({
        "Row": range(1, row_count + 1), "URL": raw_urls,
        "Risk Level": risk_levels, "Risk Score": pd.array(risk_scores, dtype="Int64"),
        "Reasons": reasons, "HTTP Warning": warnings
    })
    if label_column is not None:
        result["Actual Label"] = source[label_column].map(batch_actual_label)

    total_steps = len(inputs) * len(algorithms)
    done = 0
    for algorithm in algorithms:
        outcomes = ["Invalid URL"] * row_count
        if valid_rows:
            classifier = scanner_load(algorithm)
            for start in range(0, len(inputs), BATCH_SIZE):
                chunk = inputs[start:start + BATCH_SIZE]
                predicted = classifier.predict(chunk)
                if len(predicted) != len(chunk):
                    raise ValueError("Unexpected number of predictions.")
                for index, value in zip(valid_rows[start:start + len(chunk)], predicted):
                    outcomes[index] = label_prediction(value)
                done += len(chunk)
                if progress is not None:
                    progress.progress(min(100, 20 + int(80 * done / max(1, total_steps))),
                                      text=f"Predicting with {algorithm}: {min(start + len(chunk), len(inputs)):,} / {len(inputs):,}")
        result[algorithm] = outcomes
        # A phishing prediction by any selected algorithm raises overall risk.
        flagged = result[algorithm].eq("Potential Phishing")
        result.loc[flagged, "Risk Level"] = "High"
        result.loc[flagged, "Reasons"] = (
            result.loc[flagged, "Reasons"] + "; " + model_risk_reason(algorithm)
        )
    if progress is not None:
        progress.progress(100, text="Analysis completed.")
    return result


def export_batch_csv(result):
    # Export the entire result table; escape formula-like strings for spreadsheets.
    export = result.copy()
    for col in export.select_dtypes(include=["object", "string"]).columns:
        export[col] = export[col].map(
            lambda value: "'" + value if isinstance(value, str) and
            value.lstrip().startswith(("=", "+", "-", "@")) else value
        )
    return export.to_csv(index=False).encode("utf-8-sig")


def evaluation_summary(result, algorithm):
    valid_labels = ["Potential Phishing", "Legitimate"]
    valid = result[result["Actual Label"].isin(valid_labels) & result[algorithm].isin(valid_labels)]
    actual, pred = valid["Actual Label"], valid[algorithm]
    tp = int(((actual == "Potential Phishing") & (pred == "Potential Phishing")).sum())
    fn = int(((actual == "Potential Phishing") & (pred == "Legitimate")).sum())
    fp = int(((actual == "Legitimate") & (pred == "Potential Phishing")).sum())
    tn = int(((actual == "Legitimate") & (pred == "Legitimate")).sum())
    n = tp + fn + fp + tn
    def divide(a, b):
        return a / b if b else None
    accuracy = divide(tp + tn, n)
    precision = divide(tp, tp + fp)
    recall = divide(tp, tp + fn)
    f1 = divide(2 * tp, 2 * tp + fp + fn)
    matrix = pd.DataFrame([[tp, fn], [fp, tn]], index=["Actual Phishing", "Actual Legitimate"],
                          columns=["Predicted Phishing", "Predicted Legitimate"])
    return n, accuracy, precision, recall, f1, matrix


def show_batch_results(result, algorithms, export_bytes):
    st.divider()
    st.subheader("📊 Dataset Analysis Results")
    invalid = int((result["Risk Level"] == "Not assessed").sum())
    a, b = st.columns(2)
    a.metric("Total URLs", f"{len(result):,}")
    b.metric("Invalid URLs", f"{invalid:,}")
    summary = []
    for algorithm in algorithms:
        counts = result[algorithm].value_counts()
        phishing = int(counts.get("Potential Phishing", 0))
        legitimate = int(counts.get("Legitimate", 0))
        scanned = phishing + legitimate
        summary.append({"Algorithm": algorithm, "Phishing": phishing, "Legitimate": legitimate})
        st.markdown(f"**{algorithm}**")
        a, b, c = st.columns(3)
        a.metric("Phishing", f"{phishing:,}")
        b.metric("Legitimate", f"{legitimate:,}")
        c.metric("Predicted Phishing Rate", f"{phishing / scanned:.1%}" if scanned else "N/A")
    st.caption("Predicted class counts; phishing rate excludes invalid rows.")
    st.bar_chart(pd.DataFrame(summary).set_index("Algorithm"))
    if len(algorithms) == 2:
        both_valid = (result[algorithms[0]] != "Invalid URL") & (result[algorithms[1]] != "Invalid URL")
        disagreements = int((both_valid & (result[algorithms[0]] != result[algorithms[1]])).sum())
        st.caption(f"Models disagree on {disagreements:,} successfully scanned URL records.")
    st.markdown("**Overall risk distribution**")
    risk_counts = result["Risk Level"].value_counts().reindex(["Low", "Medium", "High", "Not assessed"], fill_value=0)
    st.bar_chart(risk_counts.rename("URLs"))
    st.caption("Any potential phishing prediction results in High overall risk. "
               "URL indicator scores are separate from model confidence.")

    st.subheader("Detailed Scan Results")
    filter_model = st.selectbox("Filter by algorithm", algorithms, key="pg_batch_filter_model")
    filter_prediction = st.selectbox("Filter by prediction",
        ["All results", "Potential Phishing", "Legitimate", "Invalid URL"],
        key="pg_batch_filter_prediction")
    shown = result if filter_prediction == "All results" else result[result[filter_model] == filter_prediction]
    # Full results remain downloadable; limit the interactive display for large files.
    st.caption(f"Showing {min(1000, len(shown)):,} of {len(shown):,} matching rows. Download for the full results.")
    st.dataframe(shown.head(1000), use_container_width=True, hide_index=True,
                 column_config={"URL": st.column_config.TextColumn("URL"), "Reasons": st.column_config.TextColumn("Reasons")})
    st.download_button("⬇ Download All Results (CSV)", data=export_bytes,
                       file_name="phishguard_batch_results.csv", mime="text/csv",
                       key="pg_batch_download", use_container_width=True)

    if "Actual Label" in result.columns:
        st.subheader("Model Evaluation on Uploaded Labels")
        st.caption("Metrics use only valid predictions with recognized actual labels. "
                   "Use a held-out dataset that was not used in training for a reliable test. "
                   "The app cannot independently confirm that the uploaded URLs are unseen. Phishing (0) is the positive class.")
        rows = []
        matrices = []
        def percent(value):
            return f"{value:.4%}" if value is not None else "N/A"
        for algorithm in algorithms:
            n, acc, precision, recall, f1, matrix = evaluation_summary(result, algorithm)
            rows.append({"Algorithm": algorithm, "Evaluated": n, "Accuracy": percent(acc),
                         "Precision": percent(precision), "Recall": percent(recall), "F1-score": percent(f1)})
            matrices.append((algorithm, matrix, n))
        st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
        for algorithm, matrix, n in matrices:
            st.markdown(f"**{algorithm} — Confusion Matrix**")
            st.caption(f"{n:,} evaluated; {len(result)-n:,} excluded. Rows: actual; columns: predicted.")
            st.dataframe(matrix, use_container_width=True)


def page_batch_scan():
    st.write("Upload a CSV dataset to analyse multiple URLs at once.")
    st.caption("Use a CSV with a URL column. An actual-label column is optional. "
               "Please do not upload private links, personal information or passwords. "
               f"Limit: {MAX_BATCH_ROWS:,} rows and {MAX_BATCH_BYTES // 1024**2} MB.")
    uploaded = st.file_uploader("Choose a CSV file", type=["csv"], key="pg_batch_file")
    if uploaded is None:
        st.session_state.pop("pg_batch_result", None)
        return
    if uploaded.size > MAX_BATCH_BYTES:
        st.error("The CSV file exceeds the 100 MB limit.")
        st.session_state.pop("pg_batch_result", None)
        return
    try:
        uploaded.seek(0)
        preview = pd.read_csv(uploaded, nrows=5, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    except Exception:
        st.error("Cannot read the CSV. Please check the header and save it as UTF-8 CSV.")
        st.session_state.pop("pg_batch_result", None)
        return
    if preview.empty:
        st.warning("The CSV does not contain any URL records.")
        st.session_state.pop("pg_batch_result", None)
        return

    columns = list(preview.columns)
    url_index = next((i for i, col in enumerate(columns)
                      if col.strip().lower() in ("url", "urls", "website", "website url", "link")), 0)
    url_column = st.selectbox("Select URL column", columns, index=url_index, key="pg_batch_url_col")
    label_options = [None] + [c for c in columns if c != url_column]
    label_column = st.selectbox("Actual label column (optional)", label_options,
        format_func=lambda value: "None — predictions only" if value is None else value,
        key="pg_batch_label_col")
    if label_column is not None:
        st.caption("Expected label mapping: 0 = Phishing; 1 = Legitimate. Text labels 'Phishing' and 'Legitimate' are also accepted.")
    st.markdown("**Dataset Preview**")
    st.dataframe(preview[[url_column] + ([label_column] if label_column is not None else [])],
                 hide_index=True, use_container_width=True)
    choice = st.radio("Select Machine Learning Algorithm", MODEL_CHOICES, key="pg_batch_algorithm")
    algorithms = scanner_models(choice)

    import hashlib
    signature = (hashlib.sha256(uploaded.getbuffer()).hexdigest(), url_column, label_column, choice)
    saved = st.session_state.get("pg_batch_result")
    if saved is not None and saved["signature"] != signature:
        st.session_state.pop("pg_batch_result", None)
    if st.button("🔍 Analyse Dataset", key="pg_batch_analyse", use_container_width=True):
        st.session_state.pop("pg_batch_result", None)
        bar = st.progress(0, text="Reading the dataset...")
        try:
            uploaded.seek(0)
            source = pd.read_csv(uploaded, usecols=[url_column] + ([label_column] if label_column is not None else []),
                                 nrows=MAX_BATCH_ROWS + 1, dtype=str, keep_default_na=False, encoding="utf-8-sig")
            if source.empty or len(source) > MAX_BATCH_ROWS:
                st.warning(f"Upload between 1 and {MAX_BATCH_ROWS:,} rows.")
                return
            result = build_batch_results(source, url_column, label_column, algorithms, bar)
            export = export_batch_csv(result)
            st.session_state.pg_batch_result = {"signature": signature, "result": result,
                                                 "algorithms": algorithms, "export": export}
        except FileNotFoundError as exc:
            st.error(str(exc) + ". Upload the model beside app_multipage.py.")
        except Exception:
            st.error("Dataset analysis failed. Check the CSV format and saved model files.")
        finally:
            bar.empty()
    saved = st.session_state.get("pg_batch_result")
    if saved is not None and saved["signature"] == signature:
        show_batch_results(saved["result"], saved["algorithms"], saved["export"])
        st.button("Clear Batch Results", key="pg_batch_clear",
                  on_click=lambda: st.session_state.pop("pg_batch_result", None))


def page_scanner():
    # Do not display cached results made with the previous risk policy.
    if st.session_state.get("pg_scanner_risk_version") != 2:
        st.session_state.pg_last = None
        st.session_state.pop("pg_batch_result", None)
        st.session_state.pg_scanner_risk_version = 2
    st.title("🔍 URL Security Scanner")
    st.write("Analyse a website address or a CSV dataset before visiting.")
    st.caption("The Model Performance page contains previously recorded research results. "
               "Use a labelled, held-out CSV to evaluate the currently loaded models.")
    single_tab, csv_tab = st.tabs(["🔍 Single URL Scan", "📂 Upload CSV"])
    with single_tab:
        page_single_scan()
    with csv_tab:
        page_batch_scan()
    st.caption("Predictions are based on URL text only and do not guarantee website safety. "
               "Single-scan history retains up to 200 model results in this browser session; "
               "only website origins are recorded, not paths, queries or fragments. "
               "Batch results stay separate and can be downloaded.")
    st.button("View Scan History →", on_click=go_to, args=("Scan History",), use_container_width=True)


def page_history():
    st.title("🕒 Scan History")
    st.write("Review and manage your previous URL scans.")
    records = [
        {
            **r,
            "Website origin": str(r.get("Website origin", "Unknown URL")),
            "Prediction": r.get("Prediction", "Unknown"),
            "HTTP Warning": r.get("HTTP Warning", "No"),
            "Model score": r.get("Model score", None),
            "Scanned at": str(r.get("Scanned at", "Time unavailable")),
        }
        for r in st.session_state.pg_history if isinstance(r, dict)
    ]
    a,b,c,d = st.columns(4)
    a.metric("Total Scans", len(records))
    b.metric("Legitimate", sum(r["Prediction"] == "Legitimate" for r in records))
    c.metric("Potential Phishing", sum(r["Prediction"] == "Potential Phishing" for r in records))
    d.metric("HTTP Warnings", sum(r["HTTP Warning"] == "Yes" for r in records))
    st.subheader("Recent Scans")
    a,b = st.columns([2,1])
    search = a.text_input("Search URL", placeholder="Search by domain...", key="pg_search")
    selected = b.selectbox("Filter result", ["All results", "Legitimate", "Potential Phishing", "HTTP Warnings"])
    shown = [r for r in reversed(records) if search.strip().lower() in r["Website origin"].lower() and (selected == "All results" or r["Prediction"] == selected or (selected == "HTTP Warnings" and r["HTTP Warning"] == "Yes"))]
    if not shown:
        html('<div class="pg-card"><b>No matching scan records.</b><br><span class="pg-muted">Use the URL Scanner to add your first result, or change the filter.</span></div>')
    for r in shown:
        phishing = r["Prediction"] == "Potential Phishing"
        tag = '<span class="pg-tag" style="background:#fee2e2;color:#991b1b">⚠ Potential Phishing</span>' if phishing else '<span class="pg-tag" style="background:#dcfce7;color:#166534">✓ Legitimate</span>'
        http = '<span class="pg-tag" style="background:#fef3c7;color:#92400e">⚠ HTTP warning</span>' if r["HTTP Warning"] == "Yes" else ""
        score = f' · Model score {r["Model score"]:.1f}%' if isinstance(r["Model score"], (int,float)) else ""
        html(f'<div class="pg-record"><div class="url">🌐 {escape(r["Website origin"])}</div>{tag}{http}<div class="time">{escape(r["Scanned at"])}{score}</div></div>')
    a,b = st.columns(2)
    a.download_button("⬇ Download CSV", data=csv_text(shown), file_name="phishguard_scan_history.csv", mime="text/csv", disabled=not shown, use_container_width=True)
    if b.button("🗑 Clear History", disabled=not records, use_container_width=True):
        st.session_state.pg_clear = True
    if st.session_state.pg_clear:
        st.warning("Clear all scan records in this session? This cannot be undone.")
        a,b = st.columns(2)
        a.button("Yes, clear all", on_click=clear_history, use_container_width=True)
        b.button("Cancel", on_click=lambda: st.session_state.update(pg_clear=False), use_container_width=True)
    st.caption("🔒 Session-only history. The latest 200 records are kept separately for each browser session; refreshing or closing the session may erase them. Export first if needed. Only origins are stored; downloads contain the currently filtered records.")


def page_performance():
   import pandas as pd
   st.title("📊 Model Performance")
   st.write(
       "Comparison of Logistic Regression "
       "and Random Forest Models"
   )
   # Confusion Matrix values
   # Logistic Regression
   lr_tp, lr_fn, lr_fp, lr_tn = 19940, 164, 1, 26969
   # Random Forest
   rf_tp, rf_fn, rf_fp, rf_tn = 19955, 149, 15, 26955
   # Calculate evaluation metrics
   def calculate_metrics(tp, fn, fp, tn):
       total = tp + fn + fp + tn
       accuracy = (tp + tn) / total * 100
       precision = tp / (tp + fp) * 100
       recall = tp / (tp + fn) * 100
       f1 = (
           2 * precision * recall
           / (precision + recall)
       )
       return {
           "Accuracy": accuracy,
           "Precision": precision,
           "Recall": recall,
           "F1-score": f1
       }
   # Calculate both models
   lr = calculate_metrics(
       lr_tp, lr_fn, lr_fp, lr_tn
   )
   rf = calculate_metrics(
       rf_tp, rf_fn, rf_fp, rf_tn
   )
   # Model Comparison
   st.subheader("Model Comparison")
   st.caption(
       "Performance comparison of two machine learning models. "
       "All metric values are percentages (%)."
   )
   comparison = pd.DataFrame({
       "Metric": [
           "Accuracy",
           "Precision",
           "Recall",
           "F1-score"
       ],
       "Logistic Regression": [
           lr["Accuracy"],
           lr["Precision"],
           lr["Recall"],
           lr["F1-score"]
       ],
       "Random Forest": [
           rf["Accuracy"],
           rf["Precision"],
           rf["Recall"],
           rf["F1-score"]
       ]
   })
   st.dataframe(
       comparison.set_index("Metric").style.format("{:.4f}%"),
       use_container_width=True
   )
   # Model Accuracy
   st.subheader("Accuracy Comparison")
   col1, col2 = st.columns(2)
   with col1:
       st.metric(
           "Logistic Regression",
           f"{lr['Accuracy']:.4f}%"
       )
   with col2:
       st.metric(
           "Random Forest",
           f"{rf['Accuracy']:.4f}%"
       )
   # Confusion Matrices
   st.subheader("Confusion Matrices")
   st.caption(
       "Rows represent actual classes. "
       "Columns represent predicted classes."
   )
   lr_cm = pd.DataFrame(
       [
           [lr_tp, lr_fn],
           [lr_fp, lr_tn]
       ],
       index=[
           "Actual Phishing",
           "Actual Legitimate"
       ],
       columns=[
           "Predicted Phishing",
           "Predicted Legitimate"
       ]
   )
   rf_cm = pd.DataFrame(
       [
           [rf_tp, rf_fn],
           [rf_fp, rf_tn]
       ],
       index=[
           "Actual Phishing",
           "Actual Legitimate"
       ],
       columns=[
           "Predicted Phishing",
           "Predicted Legitimate"
       ]
   )
   col1, col2 = st.columns(2)
   with col1:
       st.markdown("**Logistic Regression**")
       st.dataframe(lr_cm, use_container_width=True)
   with col2:
       st.markdown("**Random Forest**")
       st.dataframe(rf_cm, use_container_width=True)
   # Model Explanation
   st.subheader("Model Performance Analysis")
   st.markdown("""
   **1. Logistic Regression**
   Logistic Regression is a linear classification algorithm.
   It estimates the probability of a URL belonging to a
   phishing or legitimate class using extracted TF-IDF features.
   **2. Random Forest**
   Random Forest is an ensemble learning algorithm.
   It combines multiple decision trees to make predictions
   and classify phishing and legitimate URLs.
   **3. Performance Comparison**
   Both models achieve high classification accuracy.
   Random Forest provides slightly higher accuracy and recall,
   while Logistic Regression produces fewer false positives.
   **4. Conclusion**
   Both models are effective for phishing URL detection.
   Random Forest achieves slightly higher overall accuracy
   on the recorded test set.
   """)
   st.caption(
       "Note: These results are based on the recorded "
       "80/20 train-test evaluation."
   )


def page_safety():
    st.title("🛡️ Stay Safe Online")
    st.write("Learn to recognise suspicious links and protect your information.")
    for icon,title,body in [("🔗","Check the domain","Inspect the actual hostname for unfamiliar names, misspellings or lookalike characters. Open trusted sites from a bookmark or type the known address yourself."),("🔒","Understand HTTP and HTTPS","HTTP does not encrypt the connection. HTTPS can encrypt transport when the certificate is valid, but phishing sites can also use HTTPS."),("🔑","Protect your credentials","Do not enter passwords, one-time codes or payment details after following a suspicious link. Use a password manager and multifactor authentication."),("✉️","Be careful with unexpected messages","Verify requests for money or urgent account updates using a separate trusted contact method."),("🚨","Respond to suspected phishing","Do not open the link. Report it to your organisation or the relevant service. If you already entered credentials, change them through the official site and contact the provider.")]:
        html(f'<div class="pg-card"><b>{icon} {title}</b><br><span class="pg-muted">{body}</span></div>')
    st.button("Check a URL →", on_click=go_to, args=("URL Scanner",), use_container_width=True)


def page_feedback():
    st.title("💬 Your Feedback Matters")
    st.write("Help evaluate the user experience of this research prototype.")
    with st.form("pg_feedback_form", clear_on_submit=True):
        rating = st.slider("Overall experience (1 = poor, 5 = excellent)",1,5,4)
        easy = st.radio("Was the scanner easy to use?", ["Yes","Somewhat","No"], horizontal=True)
        clear = st.radio("Were the warning messages clear?", ["Yes","Somewhat","No"], horizontal=True)
        comment = st.text_area("Suggestions (optional)", placeholder="Please do not include personal details or URLs.", max_chars=1000)
        consent = st.checkbox("I agree to record this anonymous feedback for research in this session.")
        submit = st.form_submit_button("Save Feedback", use_container_width=True)
    if submit:
        if not consent:
            st.warning("Please select the consent checkbox before saving.")
        else:
            record = {"Rating":rating,"Easy to use":easy,"Warnings clear":clear,"Suggestions":comment.strip(),"Time":local_time()}
            st.session_state.pg_feedback = (st.session_state.pg_feedback + [record])[-100:]
            st.success("Feedback saved in your current session. Download it to share with the researcher.")
    if st.session_state.pg_feedback:
        st.download_button("⬇ Download My Feedback", data=csv_text(st.session_state.pg_feedback), file_name="phishguard_feedback.csv", mime="text/csv", use_container_width=True)
    st.caption("This prototype does not send feedback to the developer or a shared database. Feedback stays in your session unless you export and share it. A consent-based collection service can be added before public deployment if required.")


def page_about():
    st.title("ℹ️ About PhishGuard")
    html(f'<div class="pg-card"><div class="pg-muted">DEVELOPED BY</div><b>{escape(DEVELOPER_NAME)}</b><hr><b>Phishing URL Detection Using Machine Learning</b><p>A cybersecurity research prototype designed to identify potentially suspicious URL patterns and raise user awareness.</p></div>')
    st.subheader("Methodology")
    st.markdown("""
   ### 1. Dataset
   - PhishUSIIL Phishing URL Dataset
   - Binary Classification
   - 0 = Phishing
   - 1 = Legitimate
   ### 2. Data Preprocessing
   - Data cleaning
   - Data preparation
   - Label preparation
   ### 3. Train-Test Split
   - 80% Training Data
   - 20% Testing Data
   - Stratified splitting
   ### 4. Feature Extraction
   - Character-level TF-IDF Vectorization
   - Character n-grams (2 to 4)
   - Maximum features: 30,000 for Logistic Regression
   - Maximum features: 5,000 for Random Forest
   ### 5. Machine Learning Models
   **Logistic Regression**
   - Linear classification algorithm
   - Uses TF-IDF features
   - Maximum iterations: 1000
   **Random Forest**
   - Ensemble learning algorithm
   - Uses multiple decision trees
   - Number of trees: 30
   - Maximum depth: 20
   - Minimum samples per leaf: 2
   ### 6. Model Evaluation
   Both models are evaluated using:
   - Accuracy
   - Precision
   - Recall
   - F1-score
   - Confusion Matrix
   ### 7. Model Comparison
   - Compare Logistic Regression and Random Forest
   - Evaluate classification performance
   - Compare accuracy and other evaluation metrics
   ### 8. Web Application
   - Developed using Streamlit
   - URL scanning and phishing detection
   """)
    st.subheader("Technologies")
    st.write("Python · Pandas · Scikit-learn · Joblib · Streamlit")
    st.subheader("Dataset and limitations")
    st.markdown("Source: [UCI PhiUSIIL Phishing URL Dataset](https://archive.ics.uci.edu/dataset/967/phiusiil+phishing+url+dataset). The scanner processes only URL text and is not a substitute for professional security tools.")


with st.sidebar:
    html('<div style="color:#831843;font-size:25px;font-weight:850;margin:10px 0">🛡️ PhishGuard</div><div class="pg-muted">Intelligent URL Detection System</div>')
    st.divider()
    page = st.radio("WORKSPACE", list(PAGES), format_func=lambda name: f"{PAGES[name]}  {name}", key="pg_page")
    st.divider()
    html(f'<div class="pg-muted">Developed by</div><b style="color:#831843">{escape(DEVELOPER_NAME)}</b><div class="pg-muted">Computing Research Project</div>')

html('<div class="pg-brand"><strong>🛡️ PhishGuard</strong><small>Phishing URL Detection System · Machine Learning &amp; Cybersecurity</small></div>')
{"Home":page_home, "URL Scanner":page_scanner, "Scan History":page_history, "Model Performance":page_performance, "Safety Tips":page_safety, "Feedback":page_feedback, "About":page_about}[page]()
html('<div class="pg-footer">PhishGuard | Computing Research Project<br>Stay Alert. Stay Protected.<br>Predictions do not guarantee website safety.</div>')

