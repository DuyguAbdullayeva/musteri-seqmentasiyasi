# Müştəri Seqmentasiyası Platforması

k-means alqoritmi ilə müştərilərin klasterləşdirilməsi üçün interaktiv veb tətbiq.

## Quraşdırma və işə salma

```bash
pip install -r requirements.txt
streamlit run app.py
```

Brauzerdə avtomatik açılır: http://localhost:8501

## İmkanlar

- Demo məlumat (sintetik) və ya öz CSV faylınızı yükləmək
- Əlamətləri, miqyaslamanı (Standard / MinMax) və k-nı seçmək
- 3D, 2D (PCA) və scatter vizuallaşdırma
- Elbow, Silhouette və Davies-Bouldin ilə optimal k tapmaq
- Seqment profilləri, radar diaqramı, box plot müqayisəsi
- Yeni müştərinin hansı seqmentə düşdüyünü proqnozlaşdırmaq
- Nəticəni CSV kimi yükləmək

## Pulsuz yerləşdirmə (deploy)

1. Qovluğu GitHub-a yükləyin
2. https://share.streamlit.io saytında repo-nu seçib `app.py` faylını göstərin
