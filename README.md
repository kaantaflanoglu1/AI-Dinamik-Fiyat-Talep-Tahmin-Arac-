# AI Dinamik Fiyatlandırma ve Talep Tahmin Aracı

Bu proje, perakende/e-ticaret ürünleri için dinamik fiyatlandırma fırsatlarını, talep senaryolarını ve yöneticiye dönük AI açıklamalarını tek bir Streamlit dashboard içinde gösteren bir demo karar destek sistemidir.

Uygulama gerçek bir fiyatı değiştirmez, stok sistemine bağlanmaz ve canlı maliyet/rekabet verisi çekmez. Amaç; işlenmiş satış verileri, eğitim çıktıları, türetilmiş demo maliyet/marj/elasticity sinyalleri ve Gemini tabanlı açıklama katmanı ile jüriye uçtan uca çalışan bir fiyatlandırma analitiği akışı göstermektir.

## Ana Özellikler

- Çok sayfalı Streamlit dashboard:
  - Overview
  - Product Pricing
  - Scenario Analysis
  - AI Recommendations
- Ürün bazlı fiyat fırsatı kuyruğu.
- Kategori performansı, gelir trendi, talep trendi ve fiyat elasticitesi görselleştirmeleri.
- Ürün bazlı fiyat senaryosu simülasyonu.
- Expected / high-demand / volatile forecast yolları ve q10-q90 belirsizlik aralığı.
- Gemini ile yapılandırılmış öneri açıklamaları.
- Overview içinde merkezi dashboard asistanı:
  - Uygulamayı nasıl kullanacağını açıklar.
  - Ürün anahtar kelimesiyle arama yapar.
  - Kategori özetler.
  - Price elasticity, confidence, risk ve guardrail gibi metrikleri açıklar.
  - Günlük gelir trendini yorumlar.
- Manager karar kaydı:
  - approve
  - reject
  - schedule
  - apply
- Gemini devre dışıysa, API anahtarı yoksa veya model hata verirse deterministik lokal fallback açıklaması.

## Proje Mimarisi

```text
app.py
src/
  dashboard_data.py        Veri okuma, katalog üretimi, fırsat ve senaryo hesapları
  gemini_agent.py          Fiyat önerileri için Gemini JSON açıklama katmanı
  dashboard_assistant.py   Overview içindeki genel LLM dashboard asistanı
  decision_store.py        Manager kararlarını JSON dosyasına kaydeder
data/
  processed/               Dashboard runtime için işlenmiş CSV dosyaları
  recommendation_decisions.json
reports/                   Model eğitim/validasyon ve forecast raporları
models/                    Eğitim metadata dosyaları ve isteğe bağlı model pkl dosyaları
notebooks/                 Ön işleme ve model eğitim notebookları
scripts/
  preprocess_datasets.py   Ham veriden işlenmiş veri üretme scripti
```

## Veri ve Model Akışı

Dashboard runtime tarafında ana veri akışı şu şekildedir:

1. `src/dashboard_data.py`, `data/processed/online_retail_daily_product_features.csv` dosyasından ürün bazlı günlük satış özelliklerini okur.
2. `data/processed/online_retail_daily_timeseries.csv` dosyasından toplam günlük gelir/talep trendini okur.
3. `reports/global_active180_routing_decisions.csv`, `reports/global_active180_routed_validation_metrics.csv` ve `reports/global_active180_feature_group_importance.csv` dosyalarından model yönlendirme, validasyon ve feature importance sinyallerini alır.
4. `reports/global_active180_q90_spike_leakage_safe_three_forecasts_with_original_residuals.csv` varsa Scenario Analysis içinde expected, high-demand ve volatile forecast yolları kullanılır.
5. Kategori, demo unit cost, margin guardrail, elasticity, confidence, risk level ve fırsat skorları `src/dashboard_data.py` içinde deterministik olarak türetilir.
6. Streamlit arayüzü bu verilerden Overview, Product Pricing, Scenario Analysis ve AI Recommendations sayfalarını oluşturur.
7. Gemini yalnızca açıklama ve öneri metni üretir. Simülasyon matematiği, risk sınıflandırması, guardrail kontrolü ve manager karar kaydı dashboard tarafında kalır.

Önemli not: Streamlit uygulaması `.pkl` model ağırlıklarını canlı olarak yükleyip yeniden tahmin üretmez. Dashboard, eğitim sürecinden export edilmiş CSV/metadata/forecast artifact dosyalarını kullanır. `.pkl` dosyaları model eğitim çıktısı ve audit artifact olarak saklanabilir; canlı dashboard çalışması için zorunlu değildir.

## Gemini Entegrasyonu

İki ayrı Gemini katmanı vardır:

1. `src/gemini_agent.py`
   - Product Pricing, Scenario Analysis ve AI Recommendations sayfalarında kullanılır.
   - Yapılandırılmış JSON döndürür:
     - summary
     - recommended_action
     - confidence_explanation
     - reasoning
     - key_risks
     - guardrail_checks
     - manager_note
   - Gemini fiyat değişikliğini uygulamaz; yalnızca öneri ve açıklama üretir.

2. `src/dashboard_assistant.py`
   - Overview sayfasındaki merkezi LLM asistanıdır.
   - Soruya göre kompakt veri bağlamı hazırlar:
     - ürün arama
     - kategori özeti
     - metrik açıklaması
     - günlük gelir trendi
     - uygulama kullanım rehberi
     - manager attention / opportunity queue özeti
   - Tüm veri çerçevesini Gemini'ye göndermek yerine sadece ilgili küçük özet payload gönderilir.

Örnek `.env`:

```env
GEMINI_API_KEY="your_key_here"
GEMINI_MODEL="gemini-2.5-flash"
GEMINI_FALLBACK_MODELS="gemini-2.5-flash-lite,gemini-3-flash-preview"
GEMINI_TIMEOUT_SECONDS="60"
GEMINI_RETRY_ATTEMPTS="3"
GEMINI_RETRY_BACKOFF_SECONDS="2"
ENABLE_GEMINI="true"
```

`.env` dosyasını GitHub'a göndermeyin. `.env.example` sadece placeholder değerler içermelidir.

## Kurulum

Önerilen ortam, VS Code içinde kullanılan `VScodeEnv` conda environment'ıdır. Genel kurulum:

```powershell
pip install -r requirements.txt
```

## Uygulamayı Çalıştırma

Port 8501 doluysa 8502 kullanabilirsiniz:

```powershell
streamlit run app.py --server.port 8501
```

Tarayıcı:

```text
http://localhost:8502
```

Health check:

```text
http://localhost:8502/_stcore/health
```

Beklenen yanıt:

```text
ok
```

## Veri Üretimi

Eğer `data/processed/` ve gerekli `reports/*.csv` dosyaları repoda yoksa, ham veriden yeniden üretmek gerekir:

```powershell
py -3 scripts/preprocess_datasets.py
```

Model eğitim ve forecast artifact üretimi için:

```text
notebooks/train_model.ipynb
notebooks/train_model copy.ipynb
```

Bu notebooklar eğitim, routing, validasyon, feature importance ve forecast CSV artifact dosyalarını üretmek için kullanılır.

## Doğrulama Komutları

Syntax kontrolü:

```powershell
py -3 -m py_compile app.py src\dashboard_data.py src\gemini_agent.py src\dashboard_assistant.py src\decision_store.py
```

Dashboard context smoke test:

```powershell
py -3 -c "from pathlib import Path; from src.dashboard_data import build_dashboard_context; c=build_dashboard_context(Path('.')); print(len(c['catalog']), len(c['opportunities']))"
```

Dashboard assistant fallback smoke test:

```powershell
$env:ENABLE_GEMINI='false'
py -3 -c "from pathlib import Path; from src.dashboard_data import build_dashboard_context; from src.dashboard_assistant import answer_dashboard_question; c=build_dashboard_context(Path('.')); r=answer_dashboard_question('Find doormat products and summarize them', c, Path('.')); print(r['intent'], r['fallback_used'], bool(r['assistant']['answer']))"
```

