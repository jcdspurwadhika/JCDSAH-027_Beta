from pathlib import Path

import altair as alt
import joblib
import numpy as np
import pandas as pd
import streamlit as st


ROOT = Path(__file__).resolve().parent
MONTHS = {v: i for i, v in enumerate("jan feb mar apr may jun jul aug sep oct nov dec".split(), 1)}
WEEKDAYS = {v: i for i, v in enumerate("mon tue wed thu fri".split(), 1)}
NUMERIC = ["age", "campaign", "pdays", "previous", "emp.var.rate", "cons.price.idx",
           "cons.conf.idx", "euribor3m", "nr.employed"]
MODEL_URL = "https://colab.research.google.com/drive/1-54MwBTdO1qMG40NZ-CnZw6Mgp0j0i_M"


@st.cache_resource
def load_model():
    return joblib.load(ROOT / "model.joblib")


def score_candidates(data, model):
    columns = [c for c in model.feature_names_in_ if c != "previously_contacted"]
    missing = sorted(set(columns) - set(data.columns))
    if missing:
        raise ValueError("Kolom yang belum tersedia: " + ", ".join(missing))
    if data.empty:
        raise ValueError("CSV masih kosong.")

    features = data[columns].copy()
    for column in NUMERIC:
        features[column] = pd.to_numeric(features[column], errors="coerce")
        if not np.isfinite(features[column]).all():
            raise ValueError(f"Kolom {column} perlu berisi angka pada seluruh baris.")
    for column, mapping in [("month", MONTHS), ("day_of_week", WEEKDAYS)]:
        raw = features[column].astype("string").str.strip().str.lower()
        encoded = raw.map(mapping).fillna(pd.to_numeric(raw, errors="coerce"))
        if not encoded.isin(mapping.values()).all():
            raise ValueError(f"Kolom {column} memuat nilai di luar format contoh.")
        features[column] = encoded.astype("int64")
    for column in set(columns) - set(NUMERIC) - {"month", "day_of_week"}:
        features[column] = features[column].astype("string").str.strip().str.lower()
        if features[column].isna().any() or features[column].eq("").any():
            raise ValueError(f"Isi nilai kosong pada {column} sesuai arti kategorinya.")
        features[column] = features[column].astype("object")
    features["education"] = features["education"].replace(
        dict.fromkeys(["basic.4y", "basic.6y", "basic.9y"], "middle.school")
    )
    features["previously_contacted"] = features["pdays"].ne(999).astype(int)
    features = features[model.feature_names_in_]

    candidate_id = data["id_prospek"] if "id_prospek" in data else np.arange(1, len(data) + 1)
    scored = pd.DataFrame({"ID prospek": candidate_id,
                           "Skor model": model.predict_proba(features)[:, 1],
                           "Prediksi positif": model.predict(features).astype(bool)})
    return scored.sort_values("Skor model", ascending=False, kind="stable").reset_index(drop=True)


def money(value):
    return f"Rp{value / 1_000_000_000:,.2f}".replace(",", "_").replace(".", ",").replace("_", ".") + " miliar"


def evaluation():
    st.subheader("Hasil uji historis")
    st.caption("Tuned Logistic Regression · 7.664 observasi uji · Bab 9")
    a, b, c = st.columns(3)
    a.metric("Recall deposan", "64,7%")
    b.metric("Precision deposan", "28,9%")
    c.metric("Deposan tercakup", "558 dari 862")
    st.dataframe(pd.DataFrame({"Tidak deposit": [5431, 304], "Deposit": [1371, 558]},
                              index=["Aktual tidak deposit", "Aktual deposit"]), width="stretch")
    st.markdown("**Cara membaca tabel.** Kolom menunjukkan prediksi. Dari 1.929 prospek yang "
                "diprediksi positif, 558 tercatat membuka deposito. Sebanyak 304 deposan berada di luar daftar.")


def ranking():
    st.subheader("Demo daftar prioritas")
    st.info("Gunakan contoh historis atau data uji dengan skema yang sama. Model Bab 9 masih memakai "
            "informasi kampanye berjalan dan kontak terakhir. Untuk panggilan pertama, latih dan uji ulang "
            "model dengan fitur yang sudah tersedia saat daftar dibuat.")
    example = (ROOT / "contoh_prospek.csv").read_bytes()
    st.download_button("Unduh contoh format CSV", example, "contoh_prospek.csv", mime="text/csv")
    upload = st.file_uploader("Unggah CSV prospek uji", type=["csv"])
    from io import BytesIO
    try:
        data = pd.read_csv(upload if upload else BytesIO(example), sep=None, engine="python")
        st.caption("Sumber daftar: CSV unggahan." if upload else "Sumber daftar: contoh dari data uji historis.")
        ranked = score_candidates(data, load_model())
    except (ValueError, TypeError, UnicodeError) as error:
        st.error(str(error))
        return

    a, b = st.columns(2)
    a.metric("Prospek dalam daftar", len(ranked))
    b.metric("Diprediksi positif", int(ranked["Prediksi positif"].sum()))
    positives = st.checkbox("Tampilkan hanya prediksi positif", value=True)
    shown = ranked.loc[ranked["Prediksi positif"]] if positives else ranked
    st.caption("Skor dipakai untuk mengurutkan prospek. Prediksi positif mengikuti keputusan bawaan model.")
    if shown.empty:
        st.info("Tidak ada prediksi positif pada CSV ini.")
    st.dataframe(shown, width="stretch", hide_index=True,
                 column_config={"Skor model": st.column_config.NumberColumn(format="%.4f")})
    st.download_button("Unduh daftar ini", shown.to_csv(index=False), "prioritas_kontak.csv", mime="text/csv")


def cba():
    st.subheader("Simulasi CBA tiga tahun")
    st.caption("Asumsi awal Bab 10. Sebelum model memilih acak, sesudah model menghubungi prediksi positif.")
    with st.expander("Ubah asumsi", expanded=False):
        a,b,c=st.columns(3)
        pool = a.number_input("Kandidat per batch", min_value=1, value=2000, step=100)
        batches = b.number_input("Batch per tahun", min_value=1, value=1000, step=100)
        capacity = c.number_input("Panggilan acak per batch", min_value=0, value=1000, step=100)
        chosen = a.slider("Proporsi prediksi positif (%)", 0, 100, 25) / 100
        base_rate = b.number_input("Konversi acak (%)", 0.0, 100.0, 11.2, 0.1) / 100
        model_rate = c.number_input("Konversi model (%)", 0.0, 100.0, 29.0, 0.1) / 100
        contact_cost = a.number_input("Biaya per kontak (Rp)", min_value=0, value=12000, step=1000)
        contribution = b.number_input("Kontribusi per deposan (Rp)", min_value=0, value=250000, step=10000)
        fixed = c.number_input("Biaya tetap per tahun (Rp miliar)", min_value=0.0, value=8.0, step=0.5) * 1e9
        maintenance = a.number_input("Maintenance per tahun (Rp miliar)", min_value=0.0, value=1.0, step=0.1) * 1e9
        setup = b.number_input("Implementasi Tahun 1 (Rp miliar)", min_value=0.0, value=2.0, step=0.1) * 1e9
    if capacity > pool:
        st.error("Panggilan acak per batch harus paling banyak sebesar jumlah kandidat.")
        return

    before_calls, after_calls = capacity * batches, int(pool * chosen) * batches
    before_deposits, after_deposits = before_calls * base_rate, after_calls * model_rate
    before_cost = fixed + before_calls * contact_cost
    after_cost = fixed + after_calls * contact_cost + maintenance
    before_gross, after_gross = before_deposits * contribution, after_deposits * contribution
    before_net, after_net = before_gross - before_cost, after_gross - after_cost
    a,b,c = st.columns(3)
    a.metric("Biaya rutin sebelum", money(before_cost))
    b.metric("Biaya rutin sesudah", money(after_cost))
    c.metric("Manfaat bersih tambahan · 3 tahun", money(3*(after_net-before_net)-setup))

    st.dataframe(pd.DataFrame({
        "Sebelum": [before_calls, round(before_deposits), money(before_gross), money(before_net)],
        "Sesudah": [after_calls, round(after_deposits), money(after_gross), money(after_net)],
    }, index=["Kontak per tahun", "Perkiraan deposan per tahun", "Kontribusi deposito", "Manfaat bersih rutin"]).astype(str), width="stretch")
    chart = pd.DataFrame({"Tahun": [1, 2, 3], "Sebelum": [n*before_net/1e9 for n in (1,2,3)],
                          "Sesudah": [(n*after_net-setup)/1e9 for n in (1,2,3)]}).melt("Tahun", var_name="Strategi", value_name="Rp miliar")
    st.altair_chart(alt.Chart(chart).mark_line(point=True).encode(
        x=alt.X("Tahun:O", title="Tahun"), y=alt.Y("Rp miliar:Q", title="Manfaat bersih kumulatif (Rp miliar)"),
        color=alt.Color("Strategi:N", scale=alt.Scale(domain=["Sebelum", "Sesudah"], range=["#748594", "#006B62"])),
        tooltip=["Tahun", "Strategi", alt.Tooltip("Rp miliar:Q", format=".2f")],
    ).properties(height=255), width="stretch")
    st.caption("Proyeksi nominal. Biaya awal masuk Tahun 1. Hasil kampanye baru perlu diuji melalui pilot.")


st.set_page_config(page_title="Bank Marketing | Final Project", layout="wide")
st.title("Bank Marketing")
st.caption("Final Project · Prioritas panggilan kampanye deposito")
st.link_button("Buka notebook sumber", MODEL_URL)
section = st.radio("Bagian", ["Evaluasi model", "Demo prioritas", "CBA tiga tahun"],
                   horizontal=True, label_visibility="collapsed")
if section == "Demo prioritas":
    ranking()
elif section == "CBA tiga tahun":
    cba()
else:
    evaluation()
