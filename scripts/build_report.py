"""Build the project PDF report from exported notebook results.

    python build_report.py --output report.pdf --student NAME --student-id ID \
        --instructor NAME --ta NAME [--results-dir DIR]

Every number, including those in the prose, is read from --results-dir. No model is
trained here and the results directory is never written to. claim() stops the build
when a sentence is not supported by the selected results.
"""
import argparse
import csv
import json
import re
from pathlib import Path
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_RIGHT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import cm
from reportlab.lib.utils import ImageReader
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import Image, KeepTogether, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

MODELS = ["KNN", "SVM", "Random Forest", "XGBoost"]
DOI = "https://doi.org/10.24432/C5F88Q"


# ---------------------------------------------------------------- formatting
def f3(value):
    return f"{value:.3f}"


def pct(value, digits=1):
    """Format a value that is already a percentage."""
    return f"{value:.{digits}f}%"


def share(value, digits=1):
    """Format a fraction as a percentage."""
    return f"{100 * value:.{digits}f}%"


def signed(value):
    return f"{value:+.3f}".replace("-", "−")


def minus(value):
    return f"{value:.2f}".replace("-", "−")


def moved(before, after):
    """'rose from 0.611 to 0.751' with the verb taken from the data."""
    if f3(before) == f3(after):
        return f"stayed at {f3(after)}"
    return f"{'rose' if after > before else 'fell'} from {f3(before)} to {f3(after)}"


def span(before, after):
    return f"from {f3(before)} to {f3(after)}"


def size(value):
    """Absolute change, for sentences whose verb already gives the direction."""
    return f3(abs(value))


MONTH_NAMES = dict(Feb="February", Mar="March", May="May", Jun="June", Jul="July", Aug="August", Sep="September", Oct="October", Nov="November", Dec="December")
NUMBER_WORDS = {2: "Two", 3: "Three", 4: "Four", 5: "Five"}


def listed(items):
    items = list(items)
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]


def claim(condition, text):
    """Return text only if the results support it."""
    if not condition:
        raise ValueError(f"The selected results do not support this statement: {text}")
    return text


# ---------------------------------------------------------------- results
class Results:
    def __init__(self, directory):
        self.dir = Path(directory)
        self.data = json.loads((self.dir / "results.json").read_text(encoding="utf-8"))

    def __getitem__(self, key):
        return self.data[key]

    def csv(self, name):
        with (self.dir / name).open(encoding="utf-8", newline="") as stream:
            return list(csv.DictReader(stream))


def by(rows, key):
    return {row[key]: row for row in rows}


def table_a_row(R, model, prefix):
    return next(r for r in R["table_a"] if r["model"] == model and r["setting"].startswith(prefix))


# ---------------------------------------------------------------- prose shared with the notebook
def narrative(R, allow_draft=False):
    """Interpretations in light Markdown, keyed by the notebook's section markers."""
    N = {}
    audit, eda, split = R["audit"], R["eda"], by(R["split"], "subset")
    dup, checks = audit["duplicates"], audit["checks"]
    extra = dup["extra copies (rows to remove)"]
    classes = {(r["data"], r["Revenue"]): r for r in audit["class_distribution"]}
    raw_rate, clean_rate = classes["raw", 1]["percent"], classes["after de-duplication", 1]["percent"]
    codes_other = by(eda["visitor_type"], "VisitorType")["Other"]

    # ---- Task 1
    problems = [k for k, v in checks.items() if v]
    claim(checks["missing values"] == 0, "there are no missing values")
    if problems:
        quality = "There are no missing values. Some checks have non-zero counts: " + "; ".join(f"{k} ({checks[k]})" for k in problems) + ". These rows are kept unchanged."
    else:
        quality = "The file needs little repair. It has no missing values, negative counts or durations, rates outside 0 to 1, or stray spaces in its labels, so nothing is imputed."
    claim(dup["extra copies that are purchases"] == 0 and dup["extra copies with zero total duration"] == extra
          == dup["extra copies with BounceRates = ExitRates = 0.2"], "all duplicate copies are zero-duration bounces")
    N["T1"] = f"""### Data-quality decisions

{quality}

The main decision was what to do with the {extra} repeated rows. All of them are zero-duration non-purchases with bounce and exit rates of 0.2. The data have no session identifier, so some may be different visitors who left at once, and removing them may lose a little real bounce traffic. They are still removed, because the same row in training and test data would let a model, KNN above all, score a session it has already seen. This leaves {audit['clean_rows']:,} sessions and moves the purchase rate from {pct(raw_rate, 2)} to {pct(clean_rate, 2)}.

The other decisions concern the categories:

- Ten months are present; January and April are missing. `June` is renamed `Jun` to match the other labels. A month never seen in fitting would be encoded as all zeros.
- `Other` covers under 1% of visitors. Its meaning is not documented, so it stays separate instead of being merged by guesswork.
- `Browser`, `Region`, `OperatingSystems` and `TrafficType` contain codes, not quantities. Code 4 is not twice code 2. Used as numbers, they would give KNN and SVM meaningless distances and make trees split on an arbitrary order. They are one-hot encoded, and codes seen fewer than 20 times in the fitting data are pooled.

After cleaning, {pct(100 - clean_rate)} of sessions end without a purchase. A model that always predicts "no purchase" would therefore look {pct(100 - clean_rate)} accurate."""
    claim(codes_other["share_%"] < 1, "Other is below 1% of sessions")

    # ---- Task 2
    n_eda = sum(r["sessions"] for r in eda["month"])
    if n_eda != split["train"]["sessions"]:
        claim(allow_draft, "the exploration uses the training set only")
    skew = eda["skewness"]
    a, b = skew[0], skew[1]
    skew_by = by(skew, "feature")
    claim(abs(skew_by["BounceRates"]["raw skewness"] - skew_by["BounceRates"]["after log1p"]) < 0.3, "log1p hardly changes BounceRates")
    N["F1"] = (f"Both features have a long right tail: most values are small next to a few very long visits. `log1p` takes the skewness of `{a['feature']}` "
               f"from {a['raw skewness']:.2f} to {minus(a['after log1p'])} and that of `{b['feature']}` from {b['raw skewness']:.2f} to {minus(b['after log1p'])}. "
               f"The spike at zero stays, because equal values remain equal after any transform. `BounceRates` hardly changes "
               f"({skew_by['BounceRates']['raw skewness']:.2f} to {skew_by['BounceRates']['after log1p']:.2f}) since it never exceeds 0.2.")

    months = by(eda["month"], "Month")
    top = max(eda["month"], key=lambda r: r["purchase_rate_%"])
    low = min(eda["month"], key=lambda r: r["purchase_rate_%"])
    claim(months["May"]["sessions"] == max(r["sessions"] for r in eda["month"]), "May has the most traffic")
    N["F2"] = (f"{MONTH_NAMES[top['Month']]} converts best, at {pct(top['purchase_rate_%'])}. {MONTH_NAMES[low['Month']]} is lowest at {pct(low['purchase_rate_%'])}, based on only {low['sessions']:,} sessions. "
               f"May is the busiest month but converts at just {pct(months['May']['purchase_rate_%'])}, so the month tells us something that traffic volume does not.")

    pv, flag = by(eda["pagevalues"], "group"), eda["purchase_rate_by_pagevalue_flag"]
    claim(pv["buyers"]["median"] > pv["non-buyers"]["median"], "buyers have larger PageValues")
    N["F3"] = (f"`PageValues` is zero for {pct(pv['non-buyers']['PageValues = 0 (%)'])} of non-buyers but only {pct(pv['buyers']['PageValues = 0 (%)'])} of buyers. "
               f"When it is positive, {share(flag['positive'])} of sessions end in a purchase; when it is zero, {share(flag['zero'])} do. "
               "Buyers also tend to have larger positive values. This gap is the reason for the zero/non-zero flag in Task 4 and the ablation in Task 9.")

    visitors, exits = by(eda["visitor_type"], "VisitorType"), eda["exit_rate_quintiles"]
    rates = [r["purchase_rate_%"] for r in exits]
    claim(visitors["New_Visitor"]["purchase_rate_%"] > visitors["Returning_Visitor"]["purchase_rate_%"], "new visitors buy more often")
    claim(rates == sorted(rates, reverse=True), "the purchase rate falls at every ExitRates quintile")
    N["F4"] = (f"Returning visitors make up {pct(visitors['Returning_Visitor']['share_%'])} of sessions, but new visitors buy more often ({pct(visitors['New_Visitor']['purchase_rate_%'])} against {pct(visitors['Returning_Visitor']['purchase_rate_%'])}). "
               f"The purchase rate also falls at every `ExitRates` quintile, from {pct(rates[0])} to {pct(rates[-1])}. "
               f"`Other` has only {visitors['Other']['sessions']} sessions, so its rate is uncertain.")

    strong = eda["strong_correlations"]
    pair_text = listed(f"`{r['feature A']}` and `{r['feature B']}` ({r['correlation']:.2f})" for r in strong)
    N["F5"] = f"""{NUMBER_WORDS[len(strong)]} pairs are strongly correlated (|r| ≥ 0.6 before rounding): {pair_text}. Within each pair, the two features largely describe the same behaviour.

### Findings that influence the next steps

1. Some features are very skewed (up to {a['raw skewness']:.2f}), so `log1p` followed by standardisation is one of the options tested in Task 4.
2. `PageValues` separates buyers from non-buyers better than anything else plotted here. It gets a zero/non-zero flag, and Task 9 checks how much the model relies on it.
3. Correlated columns count the same behaviour twice in a KNN distance. `AvgProductTime` adds a ratio that the count and duration do not show directly, and Task 5 tests whether dropping features helps.
4. Month and visitor type matter but have no numerical order, so they are one-hot encoded.
5. Only {pct(split['train']['purchase_rate_%'])} of training sessions are purchases. F1 and average precision are therefore the main measures, not accuracy."""

    # ---- Task 3
    claim(max(s["purchase_rate_%"] for s in split.values()) - min(s["purchase_rate_%"] for s in split.values()) < 0.1, "purchase rates differ by less than 0.1 points")
    N["T3"] = (f"The purchase rates differ by less than 0.1 percentage points, so results on the three subsets are comparable. Validation and test data have {split['test']['purchases']} purchases each, "
               f"which means that finding or missing one buyer changes recall by about {100 / split['test']['purchases']:.2f} percentage points.")

    # ---- Task 4
    study = R["scaling_study"]
    sc, dist, chosen = by(study["table"], "scaling"), by(study["distance_shares"], "scaling"), study["chosen"]
    none, std, mm, log = (sc[k] for k in ("none", "standard", "minmax", "log1p + standard"))
    rf_range = max(r["Random Forest PR-AUC"] for r in study["tree_control"]) - min(r["Random Forest PR-AUC"] for r in study["tree_control"])
    xgb_range = max(r["XGBoost PR-AUC"] for r in study["tree_control"]) - min(r["XGBoost PR-AUC"] for r in study["tree_control"])
    claim(chosen == "log1p + standard", "log1p + standard is the chosen scaling")
    claim(log["KNN PR-AUC"] == max(r["KNN PR-AUC"] for r in study["table"]) and log["SVM PR-AUC"] == max(r["SVM PR-AUC"] for r in study["table"]),
          "log1p + standard has the best PR-AUC for both models")
    claim(none["KNN PR-AUC"] < mm["KNN PR-AUC"] < std["KNN PR-AUC"], "KNN ordering none < minmax < standard")
    claim(none["SVM F1"] < 0.1, "the unscaled SVM finds almost no buyers")
    N["T4"] = f"""### Discussion of the scaling study

KNN compares sessions by distance, and the RBF kernel is computed from the same distance. A column with large numbers can therefore hide all the others. Without scaling, `{dist['none']['largest contributor']}` alone supplies {pct(dist['none']['its share (%)'])} of the expected squared distance, while the {dist['none']['one-hot columns']} one-hot columns together supply less than 0.001%. KNN reaches a PR-AUC of only {f3(none['KNN PR-AUC'])}, and the SVM finds almost no buyers at 0.50 (F1 {f3(none['SVM F1'])}).

MinMax scaling causes the opposite problem. A few very long sessions squeeze most numerical values close to zero, but every one-hot column still spans 0 to 1. The one-hot columns then supply {pct(dist['minmax']['one-hot share of squared distance (%)'])} of the distance, compared with {pct(dist['log1p + standard']['one-hot share of squared distance (%)'])} under the chosen option. KNN ends up matching sessions mostly on browser, region and month, and its PR-AUC is {f3(mm['KNN PR-AUC'])}.

Standardisation fixes the scale but leaves the long tails. Applying `log1p` first raises PR-AUC {span(std['KNN PR-AUC'], log['KNN PR-AUC'])} for KNN and {span(std['SVM PR-AUC'], log['SVM PR-AUC'])} for SVM. The SVM's F1 barely changes ({f3(std['SVM F1'])} and {f3(log['SVM F1'])}).

Random Forest and XGBoost only ask whether a value lies above or below a cut-point, and none of these scalings changes the order of values. Their PR-AUC varies by just {rf_range:.4f} and {xgb_range:.4f} across the four options.

The chosen option is `log1p` followed by `StandardScaler`, which has the best PR-AUC for both KNN and SVM. All four models use it from here on, so later comparisons share the same preprocessing."""
    claim(dist["none"]["one-hot share of squared distance (%)"] < 0.001, "one-hot share below 0.001% without scaling")
    claim(rf_range < 0.005 and xgb_range < 0.005, "trees are insensitive to scaling")

    # ---- Task 5
    rank, selection = R["feature_ranking"], R["feature_selection"]
    agree = by(rank["agreement"], "pair")
    tops = {m: list(v.items()) for m, v in rank["top10"].items()}
    xgb_onehot = [n for n, _ in tops["XGB gain"] if re.match(r"(Month|Region|Browser|TrafficType|OperatingSystems|VisitorType|Weekend)_", n)]
    sweep = {(r["model"], r["K"]): r for r in selection["k_sweep"]}
    comp = {}
    for row in selection["comparison"]:
        comp.setdefault(row["model"], []).append(row)
    (knn_all, knn_k), (rf_all, rf_k) = comp["KNN"], comp["Random Forest"]
    kk, rk = (re.search(r"top (\d+)", r["setting"]).group(1) for r in (knn_k, rf_k))
    claim(sweep["KNN", kk]["CV PR-AUC"] > sweep["KNN", "all"]["CV PR-AUC"] and knn_k["pr_auc"] < knn_all["pr_auc"], "KNN selection helps in CV but not on validation")
    claim(rf_k["pr_auc"] < rf_all["pr_auc"] and sweep["Random Forest", rk]["CV PR-AUC"] <= sweep["Random Forest", "all"]["CV PR-AUC"], "selection does not help Random Forest")
    claim(tops["MI"][0][0] == tops["RF impurity"][0][0] == "PageValues" and tops["XGB gain"][0][0] == "HasPageValue", "PageValues features lead all rankings")
    shared_mi_rf = agree['MI vs RF impurity']['shared in top 10']
    same_ten = "MI and Random Forest impurity even pick the same ten features." if shared_mi_rf == 10 else f"MI and Random Forest impurity share {shared_mi_rf} of their top ten."
    N["T5"] = f"""### Discussion of the rankings

All three methods put a `PageValues` feature first, and {listed(f'`{n}`' for n in rank['in_all_top10'])} appear in every top ten. {same_ten} XGBoost gain is different: it shares only {agree['MI vs XGB gain']['shared in top 10']} features with MI, gives `HasPageValue` {f3(tops['XGB gain'][0][1])} of the total gain, and includes {len(xgb_onehot)} one-hot columns such as `{xgb_onehot[0]}`.

The methods measure different things. MI scores one feature at a time, so correlated counts and durations all rank high. Random Forest impurity favours continuous features because they offer many cut-points. XGBoost gain is the *average* improvement per split. A binary column can rank high after a few useful splits, and a correlated feature adds little once its partner has been used.

### Did selection help?

Not reliably. For KNN, the best subset (K = {kk}) raises cross-validated PR-AUC {span(sweep['KNN', 'all']['CV PR-AUC'], sweep['KNN', kk]['CV PR-AUC'])}. On the validation set, however, PR-AUC falls {span(knn_all['pr_auc'], knn_k['pr_auc'])} and F1 {span(knn_all['f1'], knn_k['f1'])}. Both PR-AUC changes are smaller than the standard deviation between folds with all features ({f3(sweep['KNN', 'all']['CV std'])}).

For Random Forest, cross-validation shows no gain ({f3(sweep['Random Forest', 'all']['CV PR-AUC'])} with all {rank['n_transformed_features']} columns and {f3(sweep['Random Forest', rk]['CV PR-AUC'])} with {rk}), and validation PR-AUC falls {span(rf_all['pr_auc'], rf_k['pr_auc'])}. Trees can already ignore weak columns, so removing them mostly removes information. K is not fixed here; it stays a tuning parameter in Task 8."""
    claim(knn_k["f1"] < knn_all["f1"], "KNN F1 falls with selection")
    claim(max(abs(sweep["KNN", kk]["CV PR-AUC"] - sweep["KNN", "all"]["CV PR-AUC"]), abs(knn_k["pr_auc"] - knn_all["pr_auc"])) < sweep["KNN", "all"]["CV std"],
          "KNN selection changes are within the fold standard deviation")

    # ---- Task 6
    dummy = table_a_row(R, "Dummy", "Majority")
    base = {m: table_a_row(R, m, "Baseline") for m in MODELS}
    best_base = max(MODELS, key=lambda m: base[m]["pr_auc"])
    f1_base = max(MODELS, key=lambda m: base[m]["f1"])
    acc, rec = [base[m]["accuracy"] for m in MODELS], [base[m]["recall"] for m in MODELS]
    slow_fit = max(MODELS, key=lambda m: base[m]["fit_s"])
    slow_predict = max(MODELS, key=lambda m: base[m]["predict_s"])
    fast_predict = min(MODELS, key=lambda m: base[m]["predict_s"])
    N["T6"] = f"""The dummy classifier shows why accuracy is not enough. It is {share(dummy['accuracy'])} accurate but finds no buyers, so its recall and F1 are 0. Its balanced accuracy is {f3(dummy['balanced_accuracy'])}, and its PR-AUC of {f3(dummy['pr_auc'])} is simply the purchase rate. The four real models gain only a few points of accuracy ({share(min(acc))} to {share(max(acc))}), yet they find {share(min(rec))} to {share(max(rec))} of buyers.

{best_base} has the best baseline PR-AUC ({f3(base[best_base]['pr_auc'])}) and {f1_base} the best F1 ({f3(base[f1_base]['f1'])}). KNN is last on both. With five neighbours it can give only six different scores, so its ranking is coarse.

The SVM scores come from `decision_function`. The logistic function moves the zero margin to 0.50 and keeps the ranking, but the scores are not calibrated probabilities.

{slow_fit} takes longest to train ({base[slow_fit]['fit_s']:.2f} s). {slow_predict} is slowest to score the {split['validation']['sessions']:,} validation sessions ({base[slow_predict]['predict_s']:.2f} s) and {fast_predict} is fastest ({base[fast_predict]['predict_s']:.2f} s). KNN fits in {base['KNN']['fit_s']:.2f} s because it only stores the data."""
    claim(all(base["KNN"][m] == min(base[k][m] for k in MODELS) for m in ("pr_auc", "f1")), "KNN is the weakest baseline")

    # ---- Task 7
    change = by(R["imbalance_change"], "model")
    hand = {m: table_a_row(R, m, "+ imbalance") for m in MODELS}
    gain_f1 = [m for m in MODELS if change[m]["change in f1"] > 0]
    claim(gain_f1 == ["XGBoost"], "only XGBoost gains F1 from imbalance handling")
    claim(all(change[m]["change in pr_auc"] < 0 for m in MODELS), "no model gains PR-AUC from imbalance handling")
    claim(all(change[m]["change in recall"] > 0 > change[m]["change in precision"] for m in ("KNN", "SVM", "XGBoost")), "recall up and precision down for three models")
    claim(change["Random Forest"]["change in recall"] < 0, "Random Forest loses recall")
    recall_up = max(MODELS, key=lambda m: change[m]["change in recall"])
    claim(recall_up == "SVM", "SVM gains the most recall")
    claim(change["KNN"]["change in f1"] < 0 and change["SVM"]["change in f1"] < 0 and change["Random Forest"]["change in f1"] < 0, "F1 falls for KNN, SVM and Random Forest")
    N["T7"] = f"""For KNN, SVM and XGBoost, these techniques trade precision for recall. The SVM gains the most recall, up {size(change['SVM']['change in recall'])} to {f3(hand['SVM']['recall'])}, but its precision falls by {size(change['SVM']['change in precision'])}. KNN follows the same pattern, and both end with a slightly lower F1 ({signed(change['SVM']['change in f1'])} for SVM and {signed(change['KNN']['change in f1'])} for KNN).

XGBoost is the only model whose F1 improves ({signed(change['XGBoost']['change in f1'])}, to {f3(hand['XGBoost']['f1'])}). It gains {size(change['XGBoost']['change in recall'])} in recall for a loss of {size(change['XGBoost']['change in precision'])} in precision. The training labels give a `scale_pos_weight` of {R['scale_pos_weight_train']:.3f}.

Random Forest moves the other way: recall falls by {size(change['Random Forest']['change in recall'])} and F1 by {size(change['Random Forest']['change in f1'])}. Its trees are fully grown, so most leaves are already nearly pure and the class weights have little left to correct.

PR-AUC does not improve for any model. The loss is small for Random Forest ({signed(change['Random Forest']['change in pr_auc'])}) and XGBoost ({signed(change['XGBoost']['change in pr_auc'])}) but large for KNN ({signed(change['KNN']['change in pr_auc'])}) and SVM ({signed(change['SVM']['change in pr_auc'])}). The techniques mainly change how often a model predicts "purchase"; they do not make it better at ranking sessions. For KNN, a likely reason is that repeated copies of one buyer can fill a neighbourhood of five.

Balanced accuracy gives both classes equal weight, and it rises for KNN ({signed(change['KNN']['change in balanced_accuracy'])}), SVM ({signed(change['SVM']['change in balanced_accuracy'])}) and XGBoost ({signed(change['XGBoost']['change in balanced_accuracy'])}). Overall, XGBoost benefits most: it gains recall, F1 and balanced accuracy and loses less than 0.01 in PR-AUC."""
    claim(all(change[m]["change in balanced_accuracy"] > 0 for m in ("KNN", "SVM", "XGBoost")) and change["XGBoost"]["change in pr_auc"] > -0.01, "balanced accuracy statement")

    # ---- Task 8
    tc, tuned = by(R["table_c"], "model"), by(R["tuned_validation"], "model")
    best, thr = R["best_model"], R["threshold"]["chosen"]
    runner = sorted(MODELS, key=lambda m: -tuned[m]["pr_auc"])[1]
    cv_best = max(MODELS, key=lambda m: tc[m]["best CV PR-AUC"])
    off = {"KNN": ("over-sampling ratio", "none"), "SVM": ("class_weight", None), "Random Forest": ("class_weight", None), "XGBoost": ("balance", False)}
    claim(all(tc[m]["best parameters"].get(k) == v for m, (k, v) in off.items()), "every search chose no imbalance handling")
    gains = {m: tuned[m]["pr_auc"] - base[m]["pr_auc"] for m in MODELS}
    worse = [m for m in MODELS if gains[m] < 0]
    big = max(MODELS, key=gains.get)
    at = {round(r["threshold"], 2): r for r in R["threshold"]["at_selected_points"]}
    here, half = at[round(thr, 2)], at[0.50]
    lo, hi = R["threshold"]["within_0.01_f1"]
    claim(here["f1"] > half["f1"] and here["recall"] > half["recall"] and here["precision"] < half["precision"], "the chosen threshold trades precision for recall")
    knn_p = tc["KNN"]["best parameters"]
    tuned_text = f"Tuning helps {big} most. Its PR-AUC rises {span(base[big]['pr_auc'], tuned[big]['pr_auc'])}"
    tuned_text += f", mainly because it now averages over {knn_p['n_neighbors']} neighbours instead of 5." if big == "KNN" else "."
    for m in worse:
        tuned_text += f" The tuned {m} scores slightly below its default on validation data ({f3(tuned[m]['pr_auc'])} against {f3(base[m]['pr_auc'])}). The random search tried 24 settings and did not include the exact default. The result is reported as it is."
    if cv_best != best:
        claim(tc[cv_best]["best CV PR-AUC"] - tc[best]["best CV PR-AUC"] < tc[best]["CV std"] / 2, "the CV gap is far below the fold standard deviation")
        choice = (f"{cv_best} and {best} are very close. {cv_best} has the higher CV score ({f3(tc[cv_best]['best CV PR-AUC'])} against {f3(tc[best]['best CV PR-AUC'])}), but that gap is far below the standard deviation between folds ({f3(tc[best]['CV std'])}). "
                  f"On the validation set, where the protocol compares tuned models, {best} leads {runner} with {f3(tuned[best]['pr_auc'])} against {f3(tuned[runner]['pr_auc'])}, so {best} is chosen.")
    else:
        choice = f"{best} has the highest validation PR-AUC ({f3(tuned[best]['pr_auc'])}), ahead of {runner} ({f3(tuned[runner]['pr_auc'])}), so it is used in the next steps."
    N["T8"] = f"""### Tuning results

{tuned_text}

None of the searches chose imbalance handling. This fits Task 7: average precision depends only on how sessions are ranked, and those techniques mainly move the operating point. The threshold does that job here.

{choice}

### Threshold choice

Validation F1 is highest at a threshold of **{thr:.2f}**. Compared with 0.50, recall rises {span(half['recall'], here['recall'])} while precision falls {span(half['precision'], here['precision'])}, and F1 rises {span(half['f1'], here['f1'])}. This suits a store that loses more from a missed buyer than from an unnecessary promotion. The exact value is not critical: thresholds with an F1 within 0.01 of the best lie between {lo:.2f} and {hi:.2f}."""

    # ---- Task 9
    full, cut = R["pagevalues_ablation"]["rows"]
    chance, at_key = R["pagevalues_ablation"]["chance_pr_auc"], f"F1 at {thr:.2f}"
    claim(cut["PR-AUC"] < full["PR-AUC"] and cut["F1 at 0.50"] < full["F1 at 0.50"], "performance drops without PageValues")
    claim(cut["PR-AUC"] > 1.5 * chance, "the ablated model is still well above chance")
    N["T9"] = f"""Validation PR-AUC falls {span(full['PR-AUC'], cut['PR-AUC'])} without `PageValues` and `HasPageValue`, and F1 at 0.50 falls {span(full['F1 at 0.50'], cut['F1 at 0.50'])}. Part of the F1 loss comes from applying a fixed threshold to lower scores, but even at its best threshold the reduced model reaches only {f3(cut['highest F1 at any threshold'])}, against {f3(full['highest F1 at any threshold'])}. The other features still carry some signal (a random ranking would score {f3(chance)}), but the model depends heavily on this one.

The ablation measures dependence on `PageValues` only. Neither row shows early-session performance, because page counts, durations and exit rates also describe the whole session. Measuring it would mean rebuilding every feature as of a fixed prediction time and re-evaluating the models.

It is also unclear whether `PageValues` would be available when a prediction is needed. The handout describes it as the average value of the pages visited before a transaction, taken from Google Analytics. The CSV gives one figure per session and does not say when, or from which transactions, it was calculated. It neither proves nor rules out that the figure reflects the session's own purchase. Because the model relies on it so much, the store must verify its origin and its availability at the chosen prediction time before deployment."""

    # ---- Task 10
    tb, cm_, te = by(R["table_b"], "model"), R["confusion_matrices"], {(r["data"], r["threshold"]): r for r in R["threshold_effect"]}
    iv = by(R["test_pr_auc_intervals"], "model")
    lo_key, hi_key = f"{best} minus model, 95% low", f"{best} minus model, 95% high"
    clear = [m for m in MODELS if m != best and iv[m][lo_key] > 0]
    tied = [m for m in MODELS if m != best and iv[m][lo_key] <= 0 <= iv[m][hi_key]]
    test_top = max(MODELS, key=lambda m: tb[m]["pr_auc"])
    t50, tthr = te["test", 0.5], te["test", thr]
    rival = max((m for m in MODELS if m != best), key=lambda m: tb[m]["f1"])
    extra_fp, saved_fn = cm_[best]["fp"] - cm_[rival]["fp"], cm_[rival]["fn"] - cm_[best]["fn"]
    claim(extra_fp > 0 and saved_fn > 0, "the best model trades false positives for fewer missed buyers")
    cost = by(R["business_cost"], "policy")
    ratios = [k for k in cost[best] if k != "policy"]
    wins = [int(re.search(r"\d+", k).group()) for k in ratios if cost[best][k] == min(r[k] for r in cost.values())]
    loses = [int(re.search(r"\d+", k).group()) for k in ratios if cost[best][k] != min(r[k] for r in cost.values())]
    claim(wins and loses and max(loses) < min(wins), "the best model is cheapest above some cost ratio")
    sig = ""
    if clear:
        sig += f" Its lead over {listed(clear)} is clear, since the 95% bootstrap intervals of the difference exclude zero."
    if tied:
        sig += f" Its lead over {listed(tied)} is not: " + listed(f"that interval runs from {signed(iv[m][lo_key])} to {signed(iv[m][hi_key])}" for m in tied) + "."
    up = [m for m in MODELS if gains[m] > 0]
    claim(tthr["recall"] > t50["recall"] and tthr["precision"] < t50["precision"] and tthr["f1"] > t50["f1"], "the threshold has the same effect on test data")
    top_text = f"{best}, the validation choice, also has the highest test PR-AUC ({f3(tb[best]['pr_auc'])})." if test_top == best else f"{test_top} has the highest test PR-AUC ({f3(tb[test_top]['pr_auc'])}), but the validation choice stands. {best} reaches {f3(tb[best]['pr_auc'])}."
    N["T10"] = f"""### What the comparisons show

On validation data:

- Tuning raises PR-AUC for {listed(f"{m} ({signed(gains[m])})" for m in up)}{" and lowers it for " + listed(f"{m} ({signed(gains[m])})" for m in worse) if worse else ""}.
- Selecting features lowers PR-AUC at the default settings, by {size(knn_k['pr_auc'] - knn_all['pr_auc'])} for KNN and {size(rf_k['pr_auc'] - rf_all['pr_auc'])} for Random Forest.
- Imbalance handling improves F1 only for XGBoost ({signed(change['XGBoost']['change in f1'])}) and improves PR-AUC for no model.

On the test set, lowering the {best} threshold from 0.50 to {thr:.2f} raises recall {span(t50['recall'], tthr['recall'])} and lowers precision {span(t50['precision'], tthr['precision'])}. F1 rises {span(t50['f1'], tthr['f1'])}. That gain is {'smaller than' if tthr['f1'] - t50['f1'] < here['f1'] - half['f1'] else 'at least as large as'} the one on validation data ({signed(here['f1'] - half['f1'])}), where the threshold was chosen.

{top_text}{sig}

### Recommendation

**I recommend the tuned {best} with a threshold of {thr:.2f}.** Both were chosen on validation data and not changed after seeing the test results. On the test set this model finds {cm_[best]['tp']} of {cm_[best]['tp'] + cm_[best]['fn']} buyers, with precision {f3(tb[best]['precision'])} and F1 {f3(tb[best]['f1'])}.

The closest alternative is {rival} at 0.50. {best} would flag {extra_fp} more non-buyers for a promotion ({cm_[best]['fp']} against {cm_[rival]['fp']}) but miss {saved_fn} fewer buyers ({cm_[best]['fn']} against {cm_[rival]['fn']}). It becomes the cheaper of the two once a missed buyer costs more than {extra_fp / saved_fn:.2f} times a wasted promotion. Among the assumed ratios, it is the cheapest policy at {listed(str(w) for w in wins)} to 1, but not at {listed(str(l) for l in loses)} to 1. The store should replace these assumptions with its own margin and promotion costs.

{best} is also quicker than {rival}. It trains in {tb[best]['train_s']:.2f} s and scores {split['test']['sessions']:,} sessions in {tb[best]['predict_s']:.3f} s, compared with {tb[rival]['train_s']:.2f} s and {tb[rival]['predict_s']:.3f} s.

### Limits

- Only {best} has a tuned threshold, so part of its cost advantage comes from the threshold and not the model. {rival} at a lower threshold could come close.
- The split is random, not chronological, so performance on future months is untested.
- The behaviour features describe whole sessions, so these results do not show early-session performance.
- The origin and availability of `PageValues` must be verified before deployment. Without it, validation PR-AUC is {f3(cut['PR-AUC'])} (Task 9)."""
    claim(tb[best]["train_s"] < tb[rival]["train_s"] and tb[best]["predict_s"] < tb[rival]["predict_s"], "the best model is quicker than its rival")
    claim(knn_k["pr_auc"] < knn_all["pr_auc"] and rf_k["pr_auc"] < rf_all["pr_auc"], "selection lowers validation PR-AUC")
    return N


# ---------------------------------------------------------------- PDF building blocks
INK, MUTED, RULE, BAND = (colors.HexColor(c) for c in ("#191919", "#5c5c5c", "#b9c0c9", "#eef2f7"))
ACCENT = colors.HexColor("#1757ac")


def register_fonts():
    """Embed Arial and Consolas when available; otherwise use the PDF base fonts."""
    fonts = Path("C:/Windows/Fonts")
    files = {"Body": "arial.ttf", "Body-Bold": "arialbd.ttf", "Body-Italic": "ariali.ttf", "Body-BoldItalic": "arialbi.ttf", "Mono": "consola.ttf"}
    if not all((fonts / f).exists() for f in files.values()):
        return {"body": "Helvetica", "bold": "Helvetica-Bold", "mono": "Courier"}
    for name, filename in files.items():
        pdfmetrics.registerFont(TTFont(name, str(fonts / filename)))
    pdfmetrics.registerFontFamily("Body", normal="Body", bold="Body-Bold", italic="Body-Italic", boldItalic="Body-BoldItalic")
    return {"body": "Body", "bold": "Body-Bold", "mono": "Mono"}


class Report:
    def __init__(self, results, fonts):
        self.R, self.fonts, self.story = results, fonts, []
        self.width = A4[0] - 3.5 * cm - 12   # the page frame has 6 pt padding on each side
        body, bold = fonts["body"], fonts["bold"]
        base = dict(fontName=body, textColor=INK)
        self.s = {
            "title": ParagraphStyle("title", fontName=bold, fontSize=18, leading=22, textColor=INK, spaceAfter=3),
            "sub": ParagraphStyle("sub", fontSize=10, leading=14, **{**base, "textColor": MUTED}),
            "h1": ParagraphStyle("h1", fontName=bold, fontSize=13, leading=16, textColor=ACCENT, spaceBefore=11, spaceAfter=4, keepWithNext=1),
            "h2": ParagraphStyle("h2", fontName=bold, fontSize=10, leading=13, textColor=INK, spaceBefore=5, spaceAfter=2, keepWithNext=1),
            "p": ParagraphStyle("p", fontSize=9.3, leading=12.2, spaceAfter=5, **base),
            "li": ParagraphStyle("li", fontSize=9.3, leading=12.2, spaceAfter=2.5, leftIndent=13, bulletIndent=1, bulletFontName=body, bulletFontSize=9.3, **base),
            "cap": ParagraphStyle("cap", fontSize=8.5, leading=11, spaceBefore=4, spaceAfter=3, **base),
            "cell": ParagraphStyle("cell", fontSize=8, leading=9.8, **base),
            "num": ParagraphStyle("num", fontSize=8, leading=9.8, alignment=TA_RIGHT, **base),
            "box": ParagraphStyle("box", fontSize=7.8, leading=9.8, alignment=TA_CENTER, **base),
        }
        self.tables = 0

    def rich(self, text):
        """Light Markdown to ReportLab markup."""
        text = escape(text)
        text = re.sub(r"`([^`]+)`", rf'<font name="{self.fonts["mono"]}" size="-0.6">\1</font>', text)
        text = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", text)
        return re.sub(r"(?<!\w)\*([^*\s][^*]*)\*", r"<i>\1</i>", text)

    def text(self, markdown):
        for block in markdown.strip().split("\n\n"):
            for line in block.split("\n"):
                if line.startswith("### "):
                    self.story.append(Paragraph(self.rich(line[4:]), self.s["h2"]))
                elif line.startswith("- "):
                    self.story.append(Paragraph(self.rich(line[2:]), self.s["li"], bulletText="•"))
                elif match := re.match(r"(\d+)\. (.*)", line):
                    self.story.append(Paragraph(self.rich(match[2]), self.s["li"], bulletText=f"{match[1]}."))
                else:
                    self.story.append(Paragraph(self.rich(line), self.s["p"]))
        self.story.append(Spacer(1, 2))

    def h1(self, text):
        self.story.append(Paragraph(self.rich(text), self.s["h1"]))

    def table(self, caption, header, rows, widths, left=1, bold_rows=(), text_columns=None):
        """Numbered table; the first `left` columns are text and the rest are right-aligned."""
        self.tables += 1
        total = sum(widths)
        text_columns = range(left) if text_columns is None else text_columns
        style = lambda c: self.s["cell" if c in text_columns else "num"]
        data = [[Paragraph(f"<b>{self.rich(h)}</b>", style(c)) for c, h in enumerate(header)]]
        for i, row in enumerate(rows):
            data.append([Paragraph(f"<b>{self.rich(str(v))}</b>" if i in bold_rows else self.rich(str(v)), style(c)) for c, v in enumerate(row)])
        grid = Table(data, colWidths=[self.width * w / total for w in widths], repeatRows=1)
        grid.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), BAND), ("LINEABOVE", (0, 0), (-1, 0), 0.8, INK), ("LINEBELOW", (0, 0), (-1, 0), 0.5, INK),
            ("LINEBELOW", (0, 1), (-1, -2), 0.25, RULE), ("LINEBELOW", (0, -1), (-1, -1), 0.8, INK),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"), ("TOPPADDING", (0, 0), (-1, -1), 2.2), ("BOTTOMPADDING", (0, 0), (-1, -1), 2.6),
            ("LEFTPADDING", (0, 0), (-1, -1), 4), ("RIGHTPADDING", (0, 0), (-1, -1), 4)]))
        self.story.append(KeepTogether([Paragraph(f"<b>Table {self.tables}.</b> {self.rich(caption)}", self.s["cap"]), grid, Spacer(1, 7)]))

    def figure(self, number, filename, caption, width_cm, interpretation=None):
        path = self.R.dir / filename
        pixel_w, pixel_h = ImageReader(str(path)).getSize()
        width = width_cm * cm
        parts = [Image(str(path), width=width, height=width * pixel_h / pixel_w),
                 Paragraph(f"<b>Figure {number}.</b> {self.rich(caption)}", self.s["cap"])]
        if interpretation:
            parts.append(Paragraph(self.rich(interpretation), self.s["p"]))
        self.story.append(KeepTogether(parts + [Spacer(1, 4)]))

    def pipeline(self, steps):
        cells, widths = [], []
        for i, (name, detail) in enumerate(steps):
            if i:
                cells.append(Paragraph("→", self.s["box"]))
                widths.append(0.5 * cm)
            cells.append(Paragraph(f"<b>{name}</b><br/>{self.rich(detail)}", self.s["box"]))
            widths.append(None)
        free = (self.width - 0.5 * cm * (len(steps) - 1)) / len(steps)
        row = Table([cells], colWidths=[w or free for w in widths])
        row.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "MIDDLE"), ("LEFTPADDING", (0, 0), (-1, -1), 3), ("RIGHTPADDING", (0, 0), (-1, -1), 3),
                                 *[("BOX", (c, 0), (c, 0), 0.7, ACCENT) for c in range(0, len(cells), 2)],
                                 *[("BACKGROUND", (c, 0), (c, 0), BAND) for c in range(0, len(cells), 2)]]))
        self.story.append(KeepTogether([row, Spacer(1, 6)]))


def build(R, args, fonts):
    N = narrative(R, args.allow_draft)
    doc = Report(R, fonts)
    story, split = doc.story, by(R["split"], "subset")
    draft = sum(r["sessions"] for r in R["eda"]["month"]) != split["train"]["sessions"]
    best, thr = R["best_model"], R["threshold"]["chosen"]
    tb, base = by(R["table_b"], "model"), {m: table_a_row(R, m, "Baseline") for m in MODELS}

    # ---- header
    story.append(Paragraph("Online Shoppers’ Purchase Intention", doc.s["title"]))
    story.append(Paragraph("Imbalanced binary classification with KNN, SVM, Random Forest and XGBoost", doc.s["sub"]))
    story.append(Paragraph("ENCS5141 Intelligent Systems Lab, Assignment 1 · Birzeit University", doc.s["sub"]))
    people = [("Student", f"{args.student} ({args.student_id})"), ("Instructor", args.instructor), ("Teaching assistant", args.ta), ("Personal seed", str(R["seed"]))]
    card = Table([[Paragraph(f"<b>{k}</b><br/>{escape(v)}", doc.s["cell"]) for k, v in people]], colWidths=[doc.width * w for w in (0.33, 0.24, 0.25, 0.18)])
    card.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), BAND), ("TOPPADDING", (0, 0), (-1, -1), 5), ("BOTTOMPADDING", (0, 0), (-1, -1), 6)]))
    story.extend([Spacer(1, 6), card, Spacer(1, 8)])
    full, cut = R["pagevalues_ablation"]["rows"]
    doc.text(f"""**{best} with a threshold of {thr:.2f}** found {R['confusion_matrices'][best]['tp']} of the {split['test']['purchases']} buyers in the held-out test set (recall {f3(tb[best]['recall'])}), with precision {f3(tb[best]['precision'])}, F1 {f3(tb[best]['f1'])} and average precision {f3(tb[best]['pr_auc'])}. It relies heavily on `PageValues`: removing that feature cut validation average precision {span(full['PR-AUC'], cut['PR-AUC'])}. The model was chosen from four classifiers that predict whether a browsing session ends in a purchase. All were tuned on the training set, validation data decided the final model and threshold, and the test set was scored only once.

Purchase is the positive class throughout, PR-AUC means average precision, and the threshold is 0.50 unless stated. The handout's leakage box and its Task 8 disagree on whether validation data may be used to set the threshold. This report follows Task 8 and the protocol table. Nothing is fitted on validation or test data.""")

    # ---- Task 1
    audit = R["audit"]
    doc.h1("Task 1. Load and audit the dataset")
    doc.text(f"The official UCI file has {audit['raw_shape'][0]:,} sessions, 17 input features and the target `Revenue`. Ten features are numerical and seven are categorical. Four of the categorical ones are stored as integer codes.")
    dup = audit["duplicates"]
    audit_rows = [["Rows × columns", f"{audit['raw_shape'][0]:,} × {audit['raw_shape'][1]}"], *[[k[0].upper() + k[1:], f"{v:,}"] for k, v in audit["checks"].items()],
                  *[[k[0].upper() + k[1:], f"{v:,}"] for k, v in dup.items()], ["Rows after removing the extra copies", f"{audit['clean_rows']:,}"]]
    half = (len(audit_rows) + 1) // 2
    audit_pairs = [left + right for left, right in zip(audit_rows[:half], audit_rows[half:] + [["", ""]])]
    doc.table("Audit of the raw data", ["Check", "Result", "Check", "Result"], audit_pairs, [3, 1.2, 3.6, 0.8], text_columns=(0, 2))
    doc.table("Class distribution of `Revenue`", ["Data", "Class", "Sessions", "Share"],
              [[r["data"].capitalize(), "Purchase" if r["Revenue"] else "No purchase", f"{r['count']:,}", pct(r["percent"], 2)] for r in audit["class_distribution"]], [2.4, 2, 1.2, 1.2], left=2)
    doc.text(N["T1"])

    # ---- Task 2
    n_eda = sum(r["sessions"] for r in R["eda"]["month"])
    doc.h1("Task 2. Exploratory data analysis")
    scope = f"the {n_eda:,} training sessions" if not draft else f"{n_eda:,} sessions (draft results, not limited to the training set)"
    doc.text(f"This section uses only {scope}. The split was made right after the audit, so that choices based on the plots are not influenced by validation or test sessions.")
    doc.table("Descriptive statistics of the numerical features (durations in seconds)", ["Feature", "Mean", "Std", "Median", "Max", "Zeros", "Skewness"],
              [[f"`{r['feature']}`", *[f"{float(r[c]):,.3f}" if float(r["max"]) <= 1 else f"{float(r[c]):,.1f}" for c in ("mean", "std", "50%", "max")],
                pct(float(r["zeros_%"])), f"{float(r['skewness']):.2f}"] for r in R.csv("descriptive_statistics.csv")], [3, 1.1, 1.1, 1.1, 1.2, 1, 1.1])
    frequency = []
    for column in ("VisitorType", "Weekend"):
        for r in R.csv(f"frequency_{column}.csv"):
            frequency.append([f"`{column}`", r[column].replace("_", " "), f"{int(r['sessions']):,}", pct(float(r["share_%"])), pct(float(r["purchase_rate_%"]))])
    doc.table("Frequencies of selected categorical features (months are in Figure 2)", ["Feature", "Value", "Sessions", "Share", "Purchase rate"], frequency, [2, 2.2, 1.2, 1, 1.4], left=2)
    doc.figure(1, "fig01_skewness.png", "Two most skewed features, before and after `log1p`.", 12.2, N["F1"])
    doc.figure(2, "fig02_purchase_rate_month.png", "Purchase rate and number of sessions per month.", 12.6, N["F2"])
    doc.figure(3, "fig03_pagevalues.png", "`PageValues` for buyers and non-buyers: share of zeros (left) and distribution of positive values (right).", 13.4, N["F3"])
    doc.figure(4, "fig04_visitor_exit.png", "Purchase rate by visitor type and by `ExitRates` quintile.", 15.6, N["F4"])
    pairs, findings = N["F5"].split("\n\n", 1)
    doc.figure(5, "fig05_correlation.png", "Pearson correlation of the numerical features.", 10.0, pairs)
    doc.text(findings)

    # ---- Task 3
    doc.h1("Task 3. Train, validation and test split")
    doc.text(f"The data were split once, 70/15/15 and stratified on `Revenue`, with seed {R['seed']}. This was done after removing duplicates and before any exploration or fitting.")
    doc.table("Split sizes and purchase rates", ["Subset", "Sessions", "Share", "Purchases", "Purchase rate"],
              [[r["subset"].capitalize(), f"{r['sessions']:,}", pct(r["share_%"], 2), f"{r['purchases']:,}", pct(r["purchase_rate_%"], 2)] for r in R["split"]], [2, 1, 1, 1, 1.2])
    doc.text(N["T3"])

    # ---- Task 4
    doc.h1("Task 4. Feature engineering and preprocessing")
    doc.text("""The pipeline adds four features, each computed from a single row:

- `TotalPages` and `TotalDuration` measure overall engagement across the three page types.
- `AvgProductTime` = `ProductRelated_Duration` / (`ProductRelated` + 1) separates careful reading from quick clicking.
- `HasPageValue` marks sessions with `PageValues` above zero, because most sessions are exactly zero and the step to a positive value matters.""")
    dist = by(R["scaling_study"]["distance_shares"], "scaling")
    doc.pipeline([("features", "four engineered columns"), ("prep", "numerical: scaling<br/>categorical: one-hot".replace("<br/>", "; ")), ("select", "optional mutual information, top K"),
                  ("sampler", "optional over-sampling, fit only"), ("clf", "KNN, SVM, RF or XGBoost")])
    doc.text(f"""Each fit, including each cross-validation fold, learns all of these steps from its own training data. One-hot encoding uses `handle_unknown="ignore"`. The result has {dist['none']['numerical columns']} numerical and {dist['none']['one-hot columns']} one-hot columns.

For SVM, the scores are the output of `decision_function` passed through the logistic function. This keeps the ranking and maps a margin of zero to 0.50. The result is a transformed margin, not a calibrated probability.""")
    shown = {"none": "(a) No scaling", "standard": "(b) StandardScaler", "minmax": "(c) MinMaxScaler", "log1p + standard": "(d) log1p + StandardScaler"}
    doc.table("Scaling study on the validation set, with the one-hot share of the expected squared distance", ["Numerical preprocessing", "KNN F1", "KNN PR-AUC", "SVM F1", "SVM PR-AUC", "One-hot share of distance"],
              [[shown[r["scaling"]], *[f3(r[c]) for c in ("KNN F1", "KNN PR-AUC", "SVM F1", "SVM PR-AUC")],
                "< 0.001%" if dist[r["scaling"]]["one-hot share of squared distance (%)"] < 0.001 else pct(dist[r["scaling"]]["one-hot share of squared distance (%)"])] for r in R["scaling_study"]["table"]],
              [2.7, 1, 1.2, 1, 1.2, 1.6], bold_rows=[list(shown).index(R["scaling_study"]["chosen"])])
    doc.table("Control: the same study for the tree ensembles (validation set)", ["Numerical preprocessing", "RF F1", "RF PR-AUC", "XGBoost F1", "XGBoost PR-AUC"],
              [[shown[r["scaling"]], *[f3(r[c]) for c in ("Random Forest F1", "Random Forest PR-AUC", "XGBoost F1", "XGBoost PR-AUC")]] for r in R["scaling_study"]["tree_control"]], [2.7, 1, 1.2, 1.2, 1.4])
    doc.text(N["T4"])

    # ---- Task 5
    tops = {m: list(v.items()) for m, v in R["feature_ranking"]["top10"].items()}
    doc.h1("Task 5. Feature selection")
    doc.text("`SelectKBest(mutual_info_classif)` is a pipeline step, so each fold makes its own selection. The rankings below use the training set only.")
    doc.table("Top ten features by mutual information (MI), Random Forest impurity and XGBoost gain", ["Rank", "MI", "Random Forest impurity", "XGBoost gain"],
              [[str(i + 1), *[f"{tops[m][i][0]} ({f3(tops[m][i][1])})" for m in ("MI", "RF impurity", "XGB gain")]] for i in range(10)], [0.5, 2.3, 2.3, 2.3], left=4)
    cv_of = {(r["model"], r["K"]): r for r in R["feature_selection"]["k_sweep"]}
    rows = []
    for r in R["feature_selection"]["comparison"]:
        match = re.search(r"top (\d+)", r["setting"])
        c = cv_of[r["model"], match[1] if match else "all"]
        rows.append([r["model"], r["setting"], f"{f3(c['CV PR-AUC'])} ± {f3(c['CV std'])}", *[f3(r[k]) for k in ("precision", "recall", "f1", "pr_auc")]])
    doc.table("All features versus the selected subset. K was chosen by 5-fold CV on the training set; the other columns are validation results", ["Model", "Features", "CV PR-AUC ± std", "Precision", "Recall", "F1", "PR-AUC"], rows, [1.5, 1.9, 1.7, 1, 1, 0.9, 1], left=2)
    doc.text(N["T5"])

    # ---- Tasks 6 and 7
    doc.h1("Task 6. Baseline classifiers")
    doc.text("The baselines are KNN with 5 neighbours, an RBF SVM with C = 1, a Random Forest with 300 trees, and XGBoost with 300 trees, depth 5 and learning rate 0.1. They share the same split, preprocessing and metrics, and each is timed on one thread. Table A also includes the results of Tasks 5 and 7.")
    doc.text(N["T6"])
    order = ["Dummy", *MODELS]
    table_a = sorted(R["table_a"], key=lambda r: order.index(r["model"]))
    doc.table("**(Table A)** Validation results for Tasks 5 to 7 at threshold 0.50", ["Model", "Setting", "Accuracy", "Precision", "Recall", "F1", "Bal. acc.", "PR-AUC", "Fit / predict (s)"],
              [[r["model"], r["setting"].replace("imbalance handling ", "").replace("(", "").replace(")", "") if r["setting"].startswith("+") else r["setting"],
                *[f3(r[k]) for k in ("accuracy", "precision", "recall", "f1", "balanced_accuracy", "pr_auc")], f"{r['fit_s']:.2f} / {r['predict_s']:.2f}"] for r in table_a],
              [1.65, 2.15, 1.05, 1.05, 0.85, 0.75, 1, 1, 1.5], left=2)
    doc.h1("Task 7. Class imbalance")
    doc.text("KNN has no class weights, so it uses random over-sampling to a 1:1 ratio inside the pipeline. This repeats real sessions, whereas plain SMOTE would create fractional categories in the one-hot columns. SVM uses `class_weight=\"balanced\"`, Random Forest uses `balanced_subsample`, and XGBoost uses `scale_pos_weight` recomputed from the labels of each fit. Table A shows the results.")
    doc.text(N["T7"])

    # ---- Task 8
    doc.h1("Task 8. Hyperparameter tuning and threshold selection")
    first = R["table_c"][0]
    doc.text(f"Each model is tuned with a randomized search of {first['candidates']} candidates and stratified 5-fold CV on the training set. The imbalance setting and K are part of the same search. Candidates are scored by average precision, which summarises precision and recall for buyers over all thresholds. It is not inflated by the many easy non-purchases, and it does not depend on the 0.50 cut-off.")
    show_param = lambda p: ", ".join(f"{k} = {v}" for k, v in p.items())
    doc.table("**(Table C)** Best settings from the searches, run with four parallel workers", ["Model", "Best parameters", "Best CV PR-AUC ± std", "Search time (s)"],
              [[r["model"], show_param(r["best parameters"]), f"{f3(r['best CV PR-AUC'])} ± {f3(r['CV std'])}", f"{r['search time (s)']:.0f}"] for r in R["table_c"]], [1.4, 4.4, 1.6, 1.1], left=2)
    tuned = by(R["tuned_validation"], "model")
    doc.table("Default and tuned models on the validation set at threshold 0.50", ["Model", "Default F1", "Tuned F1", "Default PR-AUC", "Tuned PR-AUC"],
              [[m, f3(base[m]["f1"]), f3(tuned[m]["f1"]), f3(base[m]["pr_auc"]), f3(tuned[m]["pr_auc"])] for m in MODELS], [1.6, 1, 1, 1.2, 1.2], bold_rows=[MODELS.index(best)])
    tuning, threshold_text = N["T8"].split("### Threshold choice")
    doc.text(tuning)
    doc.figure(6, "fig06_threshold.png", f"Precision, recall and F1 of the tuned {best} against the decision threshold on the validation set.", 11.4)
    doc.text("### Threshold choice" + threshold_text)

    # ---- Task 9
    doc.h1("Task 9. Investigating PageValues")
    doc.text(f"The best tuned {best} pipeline is refitted without `PageValues` and `HasPageValue`, the one feature derived from it. All other settings stay the same.")
    keys = ["precision", "recall", "F1 at 0.50", f"F1 at {thr:.2f}", "highest F1 at any threshold", "PR-AUC"]
    doc.table("Effect of removing PageValues (validation set)", ["Model", "Precision", "Recall", "F1 at 0.50", f"F1 at {thr:.2f}", "Highest F1", "PR-AUC"],
              [[r["model"].split(": ")[1], *[f3(r[k]) for k in keys]] for r in (full, cut)], [2, 1, 1, 1, 1, 1, 1])
    doc.text(N["T9"])

    # ---- Task 10
    doc.h1("Task 10. Final evaluation and model recommendation")
    doc.text(f"Each tuned model scored the {split['test']['sessions']:,} test sessions once, after every decision had been made. {best} uses its threshold from Task 8 and the others use 0.50.")
    doc.table("**(Table B)** Final test results", ["Model", "Thresh.", "Acc.", "Precision", "Recall", "F1", "Bal. acc.", "ROC-AUC", "PR-AUC", "Train / predict (s)"],
              [[r["model"], f"{r['threshold']:.2f}", *[f3(r[k]) for k in ("accuracy", "precision", "recall", "f1", "balanced_accuracy", "roc_auc", "pr_auc")], f"{r['train_s']:.2f} / {r['predict_s']:.3f}"] for r in R["table_b"]],
              [1.65, 0.9, 0.75, 1, 0.85, 0.75, 1, 1.1, 1, 1.7], bold_rows=[MODELS.index(best)])
    doc.figure(7, "fig07_confusion_matrices.png", "Test confusion matrices. Percentages are shares of the actual class.", 9.0)
    doc.figure(8, "fig08_pr_curves.png", f"Test precision-recall curves. The marker shows {best} at its chosen threshold.", 9.6)
    cost_keys = [k for k in R["business_cost"][0] if k != "policy"]
    doc.table("Total cost on the test set in units of one wasted promotion. The cost ratios are assumptions, not data from the store", ["Policy", *[f"Missed buyer = {re.search(r'[0-9]+', k).group()}" for k in cost_keys]],
              [[r["policy"], *[f"{r[k]:,}" for k in cost_keys]] for r in R["business_cost"]], [1.8, 1.3, 1.3, 1.3, 1.3], bold_rows=[[r["policy"] for r in R["business_cost"]].index(best)])
    doc.text(N["T10"])

    # ---- Task 11
    doc.h1("Task 11. Reproducibility")
    names = {"python": "Python", "pandas": "pandas", "numpy": "NumPy", "scipy": "SciPy", "scikit-learn": "scikit-learn", "imbalanced-learn": "imbalanced-learn", "xgboost": "XGBoost", "matplotlib": "Matplotlib", "seaborn": "seaborn"}
    doc.text(f"""Seed **{R['seed']}** is used for the split, CV folds, resampling, mutual information, searches and models. The software versions are {", ".join(f"{names.get(k, k)} {v}" for k, v in R["versions"].items())}.

To reproduce the results, install these versions and run the notebook from top to bottom with *Restart Kernel and Run All Cells*. The notebook uses a local copy of the UCI CSV or downloads it if none is found. It saves the tables, figures and metrics in a `results` folder, and this report is built from those files. Only the timings depend on the machine. The SHA-256 hash of the data file is `{audit['csv_sha256'][:32]}` `{audit['csv_sha256'][32:]}`.

### Reference

Sakar, C. O., & Kastro, Y. (2018). *Online Shoppers Purchasing Intention Dataset* [Dataset]. UCI Machine Learning Repository. {DOI}""")
    return story, draft


def main():
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, default=here.parent / "report" / "purchase_intention_report.pdf")
    parser.add_argument("--student", default="Student name")
    parser.add_argument("--student-id", default="Student ID")
    parser.add_argument("--instructor", default="Instructor name")
    parser.add_argument("--ta", default="TA name")
    parser.add_argument("--results-dir", type=Path, default=here.parent / "results")
    parser.add_argument("--allow-draft", action="store_true", help="accept results whose exploration was not limited to the training set")
    args = parser.parse_args()

    story, draft = build(Results(args.results_dir), args, fonts := register_fonts())

    def footer(canvas, document):
        canvas.saveState()
        canvas.setFont(fonts["body"], 8)
        canvas.setFillColor(MUTED)
        canvas.drawString(1.75 * cm + 6, 1 * cm, "ENCS5141 Assignment 1" + (" · DRAFT DATA" if draft else ""))
        canvas.drawRightString(A4[0] - 1.75 * cm - 6, 1 * cm, f"Page {document.page}")
        canvas.restoreState()

    pdf = SimpleDocTemplate(str(args.output), pagesize=A4, leftMargin=1.75 * cm, rightMargin=1.75 * cm, topMargin=1.5 * cm, bottomMargin=1.7 * cm,
                            title="ENCS5141 Assignment 1: Online Shoppers' Purchase Intention", author=args.student)
    pdf.build(story, onFirstPage=footer, onLaterPages=footer)
    print(f"{args.output}: {pdf.page} pages" + (" (draft data)" if draft else ""))
    if not 6 <= pdf.page <= 10:
        raise SystemExit("The report must have 6 to 10 pages.")


if __name__ == "__main__":
    main()
