"""
Müştəri Seqmentasiyası Platforması
k-means + interaktiv dashboard (Streamlit + Plotly + scikit-learn)

İşə salmaq:  streamlit run app.py
"""
import io

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import (
    davies_bouldin_score,
    silhouette_samples,
    silhouette_score,
)
from sklearn.preprocessing import MinMaxScaler, StandardScaler

st.set_page_config(page_title="Müştəri Seqmentasiyası", page_icon="🎯", layout="wide")

COLORS = ["#6C4BD6", "#E4572E", "#2E9E5B", "#F2A900", "#2D7FF9",
          "#D6336C", "#0CA5B0", "#8D6E63", "#7B8794", "#1E2761"]
NAVY, INK, MUTED = "#1E2761", "#1F2340", "#6B7090"

# ----------------------------------------------------------------------------
# Üslub
# ----------------------------------------------------------------------------
st.markdown(
    f"""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
    html, body, [class*="css"], .stMarkdown, button, input {{ font-family: 'Inter', sans-serif; }}
    .block-container {{ padding-top: 1.2rem; max-width: 1300px; }}
    .hero {{
        background: linear-gradient(120deg, {NAVY} 0%, #4A2BA8 62%, #E4572E 135%);
        padding: 30px 36px; border-radius: 20px; color: white; margin-bottom: 22px;
    }}
    .hero h1 {{ margin: 0; font-size: 2.2rem; font-weight: 800; color: white; letter-spacing: -0.5px; }}
    .hero p {{ margin: 8px 0 0 0; opacity: .9; font-size: 1.05rem; max-width: 780px; }}
    .chip {{ display:inline-block; background: rgba(255,255,255,.16); border-radius: 999px;
             padding: 4px 12px; margin: 14px 8px 0 0; font-size: .85rem; font-weight: 500; }}
    div[data-testid="stMetric"] {{
        background: #F4F5FB; padding: 16px 18px; border-radius: 16px; border: 1px solid #E6E8F4;
    }}
    div[data-testid="stMetricValue"] {{ font-weight: 800; color: {NAVY}; }}
    .seg-card {{ border-radius: 16px; padding: 16px 18px; background: #FFFFFF;
                 border: 1px solid #E6E8F4; box-shadow: 0 2px 10px rgba(30,39,97,.06); height: 100%; }}
    .seg-top {{ display:flex; align-items:center; gap:10px; margin-bottom:6px; }}
    .dot {{ width: 14px; height: 14px; border-radius: 50%; display:inline-block; flex:none; }}
    .seg-name {{ font-weight: 700; color: {INK}; font-size: 1.02rem; }}
    .seg-sub {{ color: {MUTED}; font-size: .85rem; margin-bottom: 10px; }}
    .seg-row {{ display:flex; justify-content:space-between; font-size:.88rem; padding: 3px 0;
                border-top: 1px dashed #E6E8F4; color: {INK}; }}
    .seg-row span:first-child {{ color: {MUTED}; }}
    .insight {{ background: #F4F0FF; border-radius: 14px; padding: 14px 18px; color: {INK};
                border: 1px solid #E3DBFB; margin: 6px 0 14px 0; }}
    .result-card {{ border-radius: 18px; padding: 22px 26px; color: white; margin: 10px 0 18px 0; }}
    .result-card h2 {{ color: white; margin: 0; font-weight: 800; }}
    .result-card p {{ margin: 6px 0 0 0; opacity: .92; }}
    button[data-baseweb="tab"] {{ font-weight: 600; }}
    </style>
    <div class="hero">
      <h1>🎯 Müştəri Seqmentasiyası</h1>
      <p>k-means klasterləşdirmə ilə müştəriləri davranışına görə avtomatik qruplara ayırın,
         hər seqmentin profilini görün və marketinq qərarları üçün istifadə edin.</p>
      <span class="chip">k-means</span><span class="chip">Silhouette təhlili</span>
      <span class="chip">3D vizuallaşdırma</span><span class="chip">Real vaxt proqnoz</span>
    </div>
    """,
    unsafe_allow_html=True,
)


def style_fig(fig, height=None, legend=True):
    fig.update_layout(
        template="plotly_white",
        font=dict(family="Inter, sans-serif", color=INK),
        margin=dict(l=10, r=10, t=50, b=10),
        legend=dict(orientation="h", yanchor="bottom", y=-0.25, x=0, title_text="") if legend else None,
        showlegend=legend,
        title=dict(font=dict(size=16, color=NAVY)),
    )
    if height:
        fig.update_layout(height=height)
    return fig


# ----------------------------------------------------------------------------
# Məlumat
# ----------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def generate_demo(n: int = 1000, seed: int = 42) -> pd.DataFrame:
    """5 gizli qrupdan ibarət sintetik müştəri məlumatı."""
    rng = np.random.default_rng(seed)
    # (pay, yaş, gəlir, xərc balı, aylıq ziyarət, orta səbət)
    groups = [
        (0.22, (24, 4), (28, 6), (78, 9), (9, 2), (45, 12)),
        (0.20, (45, 6), (88, 9), (82, 8), (6, 1.5), (210, 40)),
        (0.23, (38, 8), (55, 8), (50, 10), (4, 1.2), (95, 20)),
        (0.18, (50, 7), (85, 10), (20, 7), (2, 0.8), (70, 18)),
        (0.17, (29, 5), (25, 6), (22, 8), (2, 1), (30, 9)),
    ]
    rows = []
    for share, age, inc, spend, visit, basket in groups:
        m = int(n * share)
        rows.append(
            pd.DataFrame(
                {
                    "Yaş": rng.normal(*age, m).clip(18, 75).round(),
                    "İllik_gəlir_min_AZN": rng.normal(*inc, m).clip(8, 160).round(1),
                    "Xərc_balı": rng.normal(*spend, m).clip(1, 100).round(),
                    "Aylıq_ziyarət": rng.normal(*visit, m).clip(0, 20).round(),
                    "Orta_səbət_AZN": rng.normal(*basket, m).clip(5, 400).round(1),
                }
            )
        )
    df = pd.concat(rows, ignore_index=True).sample(frac=1, random_state=seed)
    df.insert(0, "Müştəri_ID", [f"M{str(i).zfill(4)}" for i in range(1, len(df) + 1)])
    return df.reset_index(drop=True)


with st.sidebar:
    st.header("⚙️ Parametrlər")
    source = st.radio("Məlumat mənbəyi", ["Demo məlumat", "CSV yüklə"], horizontal=True)

    if source == "Demo məlumat":
        n_demo = st.slider("Müştəri sayı", 300, 3000, 1000, 100)
        df = generate_demo(n_demo)
    else:
        up = st.file_uploader("CSV faylı", type=["csv"])
        if up is None:
            st.info("CSV yükləyin və ya Demo məlumata qayıdın.")
            st.stop()
        df = pd.read_csv(up)

    num_cols = df.select_dtypes(include=np.number).columns.tolist()
    id_candidates = [c for c in df.columns if "id" in c.lower()]
    default_feats = [c for c in num_cols if c not in id_candidates][:5]
    features = st.multiselect("Klasterləmə əlamətləri", num_cols, default=default_feats)
    if len(features) < 2:
        st.warning("Ən azı 2 əlamət seçin.")
        st.stop()

    k = st.slider("Klaster sayı (k)", 2, 10, 5)
    scaler_name = st.selectbox("Miqyaslama", ["StandardScaler", "MinMaxScaler"])
    seed = st.number_input("Random seed", 0, 9999, 42)
    st.caption("Demo məlumat sintetikdir (süni yaradılıb).")

# ----------------------------------------------------------------------------
# Təmizləmə və model
# ----------------------------------------------------------------------------
clean = df.dropna(subset=features).copy()
dropped = len(df) - len(clean)

scaler = StandardScaler() if scaler_name == "StandardScaler" else MinMaxScaler()
X = scaler.fit_transform(clean[features])


@st.cache_data(show_spinner="Optimal k hesablanır...")
def k_scan(X_arr: np.ndarray, seed: int, k_max: int = 10):
    res = []
    for kk in range(2, k_max + 1):
        km = KMeans(n_clusters=kk, n_init=10, random_state=seed).fit(X_arr)
        res.append(
            {
                "k": kk,
                "Inertia (WCSS)": km.inertia_,
                "Silhouette": silhouette_score(X_arr, km.labels_),
                "Davies-Bouldin": davies_bouldin_score(X_arr, km.labels_),
            }
        )
    return pd.DataFrame(res)


scan = k_scan(X, int(seed))
best_k = int(scan.loc[scan["Silhouette"].idxmax(), "k"])

model = KMeans(n_clusters=k, n_init=10, random_state=int(seed)).fit(X)
clean["Klaster"] = model.labels_
sil = silhouette_score(X, model.labels_)
dbi = davies_bouldin_score(X, model.labels_)


def find_col(feats, keys):
    for f in feats:
        if any(key in f.lower() for key in keys):
            return f
    return None


def name_segments(data: pd.DataFrame, feats: list) -> dict:
    """Klaster mərkəzlərinə görə oxunaqlı seqment adları."""
    prof = data.groupby("Klaster")[feats].mean()
    z = (prof - prof.mean()) / prof.std(ddof=0).replace(0, 1)
    inc = find_col(feats, ["gəlir", "gelir", "income"])
    spd = find_col(feats, ["xərc", "xerc", "spend", "score"])
    names, used = {}, {}
    for c in prof.index:
        if inc and spd:
            hi_i, lo_i = z.loc[c, inc] > 0.5, z.loc[c, inc] < -0.5
            hi_s, lo_s = z.loc[c, spd] > 0.5, z.loc[c, spd] < -0.5
            if hi_i and hi_s:
                base = "💎 Premium müştərilər"
            elif hi_i and lo_s:
                base = "🏦 Varlı, qənaətcil"
            elif lo_i and hi_s:
                base = "🛍️ Aktiv alıcılar"
            elif lo_i and lo_s:
                base = "😴 Passiv müştərilər"
            elif hi_s:
                base = "🛒 Yüksək xərcləyənlər"
            elif lo_s:
                base = "📉 Aşağı xərcləyənlər"
            else:
                base = "⚖️ Orta seqment"
        else:
            top = z.loc[c].idxmax().replace("_", " ")
            base = f"📊 Yüksək «{top}»"
        used[base] = used.get(base, 0) + 1
        names[c] = base if used[base] == 1 else f"{base} #{used[base]}"
    return names


seg_names = name_segments(clean, features)
clean["Seqment"] = clean["Klaster"].map(seg_names)
seg_color = {seg_names[c]: COLORS[c % len(COLORS)] for c in seg_names}
seg_order = [seg_names[c] for c in sorted(seg_names)]

# ----------------------------------------------------------------------------
# KPI
# ----------------------------------------------------------------------------
c1, c2, c3, c4 = st.columns(4)
c1.metric("Müştəri sayı", f"{len(clean):,}".replace(",", " "))
c2.metric("Klaster sayı", k, delta="optimal ✓" if k == best_k else f"optimal k = {best_k}",
          delta_color="normal" if k == best_k else "off")
c3.metric("Silhouette", f"{sil:.3f}", help="1-ə yaxın = klasterlər yaxşı ayrılıb")
c4.metric("Davies-Bouldin", f"{dbi:.3f}", help="Nə qədər kiçikdirsə, o qədər yaxşı")
if dropped:
    st.caption(f"ℹ️ {dropped} sətir çatışmayan qiymətlərə görə kənarlaşdırıldı.")

tab1, tab2, tab3, tab4, tab5 = st.tabs(
    ["📊 Klasterlər", "📈 Optimal k", "🧩 Seqmentlər", "🔮 Yeni müştəri", "📥 Nəticələr"]
)

# ----------------------------------------------------------------------------
# Tab 1
# ----------------------------------------------------------------------------
with tab1:
    sizes = clean["Seqment"].value_counts()
    biggest = sizes.index[0]
    st.markdown(
        f"<div class='insight'>💡 <b>Qısa nəticə:</b> müştərilər <b>{k}</b> seqmentə bölündü. "
        f"Ən böyük qrup <b>{biggest}</b> ({sizes.iloc[0]} nəfər, {sizes.iloc[0] / len(clean) * 100:.0f}%).</div>",
        unsafe_allow_html=True,
    )
    left, right = st.columns([3, 2])
    with left:
        mode = st.radio("Görünüş", ["3D", "2D (PCA)", "Scatter"], horizontal=True)
        if mode == "3D" and len(features) >= 3:
            fx, fy, fz = st.columns(3)
            ax = fx.selectbox("X oxu", features, 0)
            ay = fy.selectbox("Y oxu", features, 1)
            az = fz.selectbox("Z oxu", features, 2)
            fig = px.scatter_3d(
                clean, x=ax, y=ay, z=az, color="Seqment",
                color_discrete_map=seg_color, category_orders={"Seqment": seg_order},
                opacity=0.85, hover_name="Seqment",
            )
            fig.update_traces(marker=dict(size=3.5))
            fig.update_layout(scene=dict(xaxis_title=ax, yaxis_title=ay, zaxis_title=az))
            style_fig(fig, 580)
        elif mode == "2D (PCA)":
            pca = PCA(n_components=2, random_state=int(seed))
            comp = pca.fit_transform(X)
            clean["PC1"], clean["PC2"] = comp[:, 0], comp[:, 1]
            fig = px.scatter(
                clean, x="PC1", y="PC2", color="Seqment",
                color_discrete_map=seg_color, category_orders={"Seqment": seg_order}, opacity=0.8,
            )
            cent = pca.transform(model.cluster_centers_)
            fig.add_trace(
                go.Scatter(
                    x=cent[:, 0], y=cent[:, 1], mode="markers", name="Mərkəzlər",
                    marker=dict(symbol="x", size=15, color="black", line=dict(width=2)),
                )
            )
            st.caption(f"PCA 2 komponent məlumatdakı dəyişkənliyin {pca.explained_variance_ratio_.sum() * 100:.1f}%-ni izah edir.")
            style_fig(fig, 580)
        else:
            sx, sy = st.columns(2)
            ax = sx.selectbox("X oxu", features, 0)
            ay = sy.selectbox("Y oxu", features, min(1, len(features) - 1))
            fig = px.scatter(
                clean, x=ax, y=ay, color="Seqment",
                color_discrete_map=seg_color, category_orders={"Seqment": seg_order}, opacity=0.8,
            )
            style_fig(fig, 580)
        st.plotly_chart(fig, width="stretch")

    with right:
        size_df = clean["Seqment"].value_counts().reindex(seg_order).reset_index()
        size_df.columns = ["Seqment", "Say"]
        pie = px.pie(size_df, names="Seqment", values="Say", hole=0.6,
                     color="Seqment", color_discrete_map=seg_color,
                     category_orders={"Seqment": seg_order}, title="Seqmentlərin payı")
        pie.update_traces(textinfo="percent", textfont_size=13)
        style_fig(pie, 340, legend=False)
        st.plotly_chart(pie, width="stretch")

        sil_df = pd.DataFrame({"Seqment": clean["Seqment"], "Silhouette": silhouette_samples(X, model.labels_)})
        sbox = px.box(sil_df, x="Seqment", y="Silhouette", color="Seqment",
                      color_discrete_map=seg_color, category_orders={"Seqment": seg_order},
                      title="Klasterin keyfiyyəti (silhouette)")
        sbox.update_xaxes(showticklabels=False, title="")
        style_fig(sbox, 300, legend=False)
        st.plotly_chart(sbox, width="stretch")

# ----------------------------------------------------------------------------
# Tab 2
# ----------------------------------------------------------------------------
with tab2:
    st.markdown(
        f"<div class='insight'>💡 Silhouette əmsalı <b>k = {best_k}</b> üçün ən yüksəkdir "
        f"({scan.loc[scan['k'] == best_k, 'Silhouette'].iloc[0]:.3f}). "
        f"Elbow əyrisində əyilmə nöqtəsi də bu aralıqdadır.</div>",
        unsafe_allow_html=True,
    )
    a, b = st.columns(2)
    with a:
        f1 = px.line(scan, x="k", y="Inertia (WCSS)", markers=True, title="Elbow (dirsək) metodu")
        f1.update_traces(line=dict(color="#E4572E", width=3), marker=dict(size=9))
        f1.add_vline(x=k, line_dash="dash", line_color=NAVY, annotation_text=f"seçilən k={k}")
        st.plotly_chart(style_fig(f1, 380, legend=False), width="stretch")
    with b:
        f2 = px.bar(scan, x="k", y="Silhouette", title="Silhouette əmsalı", text_auto=".3f")
        f2.update_traces(marker_color=["#2E9E5B" if kk == best_k else "#B8A9EE" for kk in scan["k"]])
        st.plotly_chart(style_fig(f2, 380, legend=False), width="stretch")
    st.dataframe(
        scan.style.format({"Inertia (WCSS)": "{:.1f}", "Silhouette": "{:.3f}", "Davies-Bouldin": "{:.3f}"}),
        width="stretch", hide_index=True,
    )

# ----------------------------------------------------------------------------
# Tab 3
# ----------------------------------------------------------------------------
with tab3:
    prof = clean.groupby("Klaster")[features].mean()
    counts = clean.groupby("Klaster").size()

    st.subheader("Seqment kartları")
    show = features[:4]
    cols = st.columns(min(3, k))
    for i, c in enumerate(sorted(prof.index)):
        name = seg_names[c]
        rows = "".join(
            f"<div class='seg-row'><span>{f.replace('_', ' ')}</span><b>{prof.loc[c, f]:.1f}</b></div>" for f in show
        )
        with cols[i % len(cols)]:
            st.markdown(
                f"<div class='seg-card'><div class='seg-top'><span class='dot' style='background:{seg_color[name]}'></span>"
                f"<span class='seg-name'>{name}</span></div>"
                f"<div class='seg-sub'>{counts[c]} müştəri · {counts[c] / len(clean) * 100:.1f}%</div>{rows}</div>",
                unsafe_allow_html=True,
            )
            st.write("")

    st.subheader("Radar diaqramı")
    norm = (prof - prof.min()) / (prof.max() - prof.min()).replace(0, 1)
    radar = go.Figure()
    for c in sorted(norm.index):
        row = norm.loc[c]
        radar.add_trace(
            go.Scatterpolar(
                r=row.tolist() + [row.iloc[0]], theta=[f.replace("_", " ") for f in features] + [features[0].replace("_", " ")],
                fill="toself", name=seg_names[c], line_color=seg_color[seg_names[c]], opacity=0.55,
            )
        )
    radar.update_layout(polar=dict(radialaxis=dict(visible=True, range=[0, 1])))
    st.plotly_chart(style_fig(radar, 520), width="stretch")

    st.subheader("Əlamət üzrə müqayisə")
    feat_sel = st.selectbox("Əlamət seçin", features)
    bx = px.box(clean, x="Seqment", y=feat_sel, color="Seqment", color_discrete_map=seg_color,
                category_orders={"Seqment": seg_order}, points="outliers")
    bx.update_xaxes(title="", showticklabels=False)
    st.plotly_chart(style_fig(bx, 420, legend=True), width="stretch")

    with st.expander("Ətraflı cədvəl"):
        table = prof.copy()
        table.insert(0, "Say", counts)
        table["Pay %"] = (counts / counts.sum() * 100).round(1)
        table.index = [seg_names[i] for i in table.index]
        st.dataframe(table.round(1), width="stretch")

# ----------------------------------------------------------------------------
# Tab 4
# ----------------------------------------------------------------------------
with tab4:
    st.subheader("Yeni müştəri hansı seqmentə düşür?")
    cols = st.columns(len(features))
    new_vals = {}
    for col, f in zip(cols, features):
        lo, hi = float(clean[f].min()), float(clean[f].max())
        new_vals[f] = col.slider(f.replace("_", " "), lo, hi, float((lo + hi) / 2))
    new_scaled = scaler.transform(pd.DataFrame([new_vals]))
    cl = int(model.predict(new_scaled)[0])
    dist = np.linalg.norm(model.cluster_centers_ - new_scaled, axis=1)
    st.markdown(
        f"<div class='result-card' style='background:{COLORS[cl % len(COLORS)]}'>"
        f"<p>Proqnoz</p><h2>{seg_names[cl]}</h2>"
        f"<p>Bu müştəri {int(counts[cl])} nəfərlik qrupa ən yaxındır.</p></div>",
        unsafe_allow_html=True,
    )
    dd = pd.DataFrame({"Seqment": [seg_names[i] for i in range(k)], "Məsafə": dist})
    bar = px.bar(dd, x="Məsafə", y="Seqment", orientation="h", color="Seqment",
                 color_discrete_map=seg_color, title="Klaster mərkəzlərinə məsafə (kiçik = yaxın)")
    st.plotly_chart(style_fig(bar, 340, legend=False), width="stretch")

# ----------------------------------------------------------------------------
# Tab 5
# ----------------------------------------------------------------------------
with tab5:
    out = clean.drop(columns=[c for c in ["PC1", "PC2"] if c in clean.columns])
    st.dataframe(out, width="stretch", height=400)
    buf = io.StringIO()
    out.to_csv(buf, index=False)
    st.download_button("⬇️ Nəticəni CSV kimi yüklə", buf.getvalue().encode("utf-8-sig"),
                       "seqmentasiya_neticesi.csv", "text/csv", type="primary")
