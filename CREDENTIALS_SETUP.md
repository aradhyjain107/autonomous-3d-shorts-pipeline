# Zero-Cost Autonomous Upload Setup (YouTube Shorts + Instagram Reels)

All video generation, 3D Blender animation, custom local narration, sound effects, caption burning, and quality auditing run **100% locally and free** on your Apple Silicon Mac.  
Because YouTube/Google and Instagram/Meta require human sign-in, CAPTCHAs, and two-factor verification to create brand-new handles and authorize API access, complete these one-time free steps so the daily autonomous uploader (`pipeline/uploaders/publish_daily.py`) can post directly to your accounts.

---

## 1. YouTube Shorts (YouTube Data API v3 — Free Quota)
1. Create (or choose) your YouTube channel at [youtube.com](https://www.youtube.com).
2. Open [Google Cloud Console](https://console.cloud.google.com/) and create a free project (no billing card required for YouTube Data API v3).
3. Go to **APIs & Services -> Library**, search for **YouTube Data API v3**, and click **Enable**. (Free daily quota: `10,000` units; 1 Short upload = `1,600` units -> up to 6 free uploads/day.)
4. Go to **APIs & Services -> OAuth consent screen**:
   - Choose **External**, enter your app name & email.
   - Add scope `https://www.googleapis.com/auth/youtube.upload`.
   - Under **Publishing status**, click **Publish App** (switch from *Testing* to **In Production** — personal apps under 100 users do not need Google verification, and this prevents your refresh token from expiring every 7 days).
5. Go to **APIs & Services -> Credentials -> Create Credentials -> OAuth client ID -> Desktop app**, download the JSON, and save it to:
   `credentials/youtube_client_secret.json`
6. Run the one-time local OAuth login once:
   ```bash
   .venv/bin/python -m pipeline.uploaders.youtube_upload --auth
   ```
   *(Click **Advanced -> Go to app (unsafe)** on your own personal unverified screen to save `credentials/youtube_token.json`.)*

---

## 2. Instagram Reels (Meta Graph API Resumable Upload — Free)
1. Create (or switch) your Instagram handle to a **Professional (Creator or Business)** account in the Instagram app (free), and link it to a Facebook Page you manage.
2. Create a free developer app at [developers.facebook.com](https://developers.facebook.com/) (**Business** type) and add **Instagram Graph API**.
3. Generate a long-lived Page/Instagram User Access Token with permissions `instagram_basic`, `instagram_content_publish`, and `pages_read_engagement`, plus note your `ig_user_id`.
4. Save them to `credentials/instagram_config.json`:
   ```json
   {
     "ig_user_id": "YOUR_IG_USER_ID",
     "access_token": "YOUR_LONG_LIVED_TOKEN"
   }
   ```
   Our uploader streams local `.mp4` binaries straight to Meta's `rupload.facebook.com` endpoint—no cloud hosting or S3 bucket needed.

---

## 3. Google Colab MCP Server GPU Offload (Automated Blender 5.3 EEVEE)
1. In [Google Cloud Console](https://console.cloud.google.com/), enable **Colab API** (`colaboratory.googleapis.com`).
2. Under **Google Auth Platform -> Audience**, set **External**, add your email as a Test user, and click **Publish App** (**In Production**) so your OAuth refresh token does **not** expire after 7 days.
3. Under **Data Access**, add scope `https://www.googleapis.com/auth/colaboratory`.
4. Under **Clients -> Create OAuth client ID -> Desktop app**, tick **Use this client for an AI-powered agent**, download JSON, and save to:
   `credentials/colab_client_secret.json` (`chmod 600`).
5. Run the one-time OAuth sign-in:
   ```bash
   .venv/bin/python -m pipeline.colab_render_backend --auth --status
   ```
   This saves auto-refreshing `credentials/colab_token.json` (`chmod 600`, excluded from Drive sync and local pruning). `run_daily.py` (`--render-backend auto`) uses it automatically and falls back to local 3-worker Apple M2 rendering if Colab GPUs are temporarily unavailable.
