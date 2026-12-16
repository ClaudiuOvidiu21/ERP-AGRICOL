# 🌾 ERP AGRICOL

Platformă web profesională pentru **marketing agricol, monitorizare sistemică după modelul Polycrisis, prețuri Port Constanța (BRM), burse internaționale, corelații statistice și scenarii compuse** — 100% gratuită pe GitHub + Streamlit Cloud.

## Arhitectură (5 module integrate)
1. **Rețeaua Policrizei Agricole (6 Piloni):** monitorizează simultan *Geopolitică & Marea Neagră*, *Energie & Inputuri*, *Macro & Valutar (EUR/RON)*, *Climă & Recolte*, *Logistică & Port Constanța* și *Politici UE & Comerț*, calculând un **Indice Compozit de Contagiune (0–100)**.
2. **Port Constanța (BRM) vs. Burse & Matrice de Corelații:** extrage automat cotațiile săptămânale BRM (*FOB Constanța*, *Est*, *Vest*, *Sud*), le corelează cu seriile istorice de pe bursele internaționale (grâu, porumb, oleaginoase, petrol Brent, gaze naturale, EUR/RON) și calculează automat **matricea Pearson (r)**.
3. **Simulator de Scenarii Compuse (A × B × C):** modelează impactul simultan al șocurilor externe, al bazei FOB Constanța, al cursului EUR/RON, al costului inputurilor energetice și al duratei de stocare asupra profitului net al fermei.
4. **Radar Dual de Știri (Național + Internațional):** agregă live fluxuri RSS din România și din presa internațională, etichetate automat pe piloni și direcție de presiune pe preț.
5. **Analist AI Policriză (Google Gemini API — gratuit):** chatbot contextual care citește toate datele live și matricea de corelații înainte de a răspunde fermierului.

## Publicare gratuită în 5 minute
1. Creează un repository public pe [github.com](https://github.com) (ex. `erp-agricol`).
2. Încarcă fișierele `app.py`, `data_feeds.py`, `polycrisis_engine.py`, `requirements.txt` și `README.md`.
3. Intră pe [share.streamlit.io](https://share.streamlit.io) → **Create app** → selectează repository-ul și `app.py` → **Deploy**.
4. *(Pentru chatbot AI)* Generează o cheie gratuită în [Google AI Studio](https://aistudio.google.com) și pune-o în **Settings → Secrets**:
   ```toml
   GEMINI_API_KEY = "cheia_ta_aici"
   ```
