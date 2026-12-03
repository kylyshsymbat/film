# Movie data sources

The server imports the MovieLens Small dataset into its local SQLite catalog. MovieLens ratings provide each film's average rating and vote count; `links.csv` supplies the TMDB ID used to match a film to TMDB metadata.

To add descriptions and poster paths from TMDB, set the TMDB API Read Access Token in the server environment before starting `server.py`:

```powershell
$env:TMDB_API_READ_ACCESS_TOKEN = "your-token"
python server.py
```

The token stays on the server and must not be placed in `index.html` or committed to Git. On startup, the server enriches up to 100 linked films that do not yet have a poster path. It caches the MovieLens archive locally as `movielens-small.zip` and imports records into `user_taste.sqlite3`.

MovieLens terms prohibit commercial or revenue-bearing use without permission from GroupLens. See the [MovieLens dataset page](https://grouplens.org/datasets/movielens/) and [dataset license and data description](https://files.grouplens.org/datasets/movielens/ml-latest-README.html).

TMDB API use requires its attribution notice and logo. The app displays the notice and links TMDB in its About panel. For non-commercial use, follow [TMDB's API FAQ](https://developer.themoviedb.org/docs/faq); commercial use requires a separate license.
