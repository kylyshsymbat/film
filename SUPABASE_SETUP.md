# Supabase setup

1. In the Supabase project, open **SQL Editor**, paste `supabase_schema.sql`, and run it.
2. Copy the PostgreSQL connection string shown under **Connect**. Use the Session pooler option if the local network cannot reach the direct database host. Keep the database password private.
3. In PowerShell, from this project folder, install requirements and set the connection variables:

```powershell
python -m pip install -r server-requirements.txt
$env:SUPABASE_DB_URL = "paste-the-connection-URI-from-Supabase-Connect"
$env:SUPABASE_DB_PASSWORD = "your-database-password"
python server.py
```

If TMDB enrichment is enabled, set `TMDB_API_READ_ACCESS_TOKEN` in the same PowerShell session before starting the server. Do not put database credentials, TMDB tokens, or Supabase service-role keys in `index.html`, Git, or a public GitHub repository. The backend connects to Postgres directly; browser code never receives database credentials.

The site and API are still served by `server.py`. GitHub Pages only serves static files, so the published Pages URL cannot call this local backend. To use the app publicly, deploy the Python backend to a server and configure the frontend to call that backend over HTTPS.

If `SUPABASE_DB_URL` is not set, `server.py` starts in local SQLite fallback mode so the site can be opened for local development. In that mode, new registrations stay only in `user_taste.sqlite3` and are not synchronized to Supabase.
