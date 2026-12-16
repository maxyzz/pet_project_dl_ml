# Post Recommendation Service

A FastAPI-based recommendation system for social-network posts. The service loads user and post features from PostgreSQL, assigns each user to an experiment group, and ranks candidate posts with one of two HistGradientBoosting models.

The control group uses tabular and aggregated features. The test group also uses 15 text embedding features generated from post text.

## Features

- REST endpoint for personalized post recommendations
- Deterministic 50/50 control/test experiment assignment
- Control model based on tabular and TF-IDF-derived features
- Test model enhanced with text embeddings
- Personalized candidate selection by topic preferences
- Diversified fallback candidates from every active topic
- Popular-post fallback for unknown users
- Swagger/OpenAPI documentation available from FastAPI
- Optional LMS model-path configuration

## Project Structure

| File | Description |
|---|---|
| `app.py` | Main API implementation with control/test experiment routing |
| `database.py` | PostgreSQL connection helper |
| `schema.py` | Pydantic request and response models |
| `requirements.txt` | Python dependencies |

## How It Works

1. A request provides `user_id`, `dt`, and `limit`.
2. The user is assigned to `control` or `test` by a stable MD5-based hash.
3. The service loads the matching user-feature and post-feature tables from PostgreSQL.
4. Candidate posts are assembled from the user's preferred topics and then diversified across all topics.
5. Time features (`is_weekend`, `hour`, and `period_of_day`) are added.
6. The selected model predicts the likelihood that the user will like each candidate.
7. The highest-scoring posts are returned.
8. Unknown users receive popular posts as a fallback.

## Requirements

- Python 3.12 recommended
- PostgreSQL database
- Windows PowerShell or another terminal
- PostgreSQL credentials and feature tables

Install the dependencies:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

If PowerShell blocks environment activation, allow local scripts for the current process:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
```

## Environment Variables

Create a local environment file in the project root:

```dotenv
PG_HOST=your-postgres-host
PG_DB=your-database-name
PG_USER=your-username
PG_PASSWORD=your-password
```

The main application also supports the LMS model deployment variables:

```dotenv
IS_LMS=1
MODELS_DIR=/path/to/models
```

When `IS_LMS=1`, the API loads control and test models from `MODELS_DIR`. Otherwise, it uses the model files from the project root.

## PostgreSQL Tables

The main API reads four tables using the login hard-coded in `app.py`:

- `maksim-zatsepin-eyb5957_user_features`
- `maksim-zatsepin-eyb5957_post_features`
- `maksim-zatsepin-eyb5957_user_features_dl`
- `maksim-zatsepin-eyb5957_post_features_dl`

Before running the service, replace `YOUR_LOGIN` in `app.py` with your actual PostgreSQL login or refactor it into an environment variable.

The feature tables must include the identifiers and columns required by the corresponding model. Core columns include:

- `user_id`
- `gender`
- `age`
- `exp_group`
- `post_id`
- `text`
- `topic`
- aggregate viewed/liked counters
- `age_group`
- temporal features

The test-feature set additionally requires columns named `text_emb_0` through `text_emb_14`.

## Run the API

From the project root:

```powershell
uvicorn app:app --reload
```

Open:

- API documentation: http://127.0.0.1:8000/docs
- Alternative OpenAPI UI: http://127.0.0.1:8000/redoc

## API Endpoint

### `GET /post/recommendations/`

Query parameters:

| Parameter | Type | Required | Default | Description |
|---|---:|:---:|---:|---|
| `user_id` | integer | Yes | - | User identifier |
| `dt` | datetime | Yes | - | Request date and time |
| `limit` | integer | No | `10` | Maximum number of recommendations |

Example:

```powershell
$params = @{
  user_id = 256
  dt = "2026-12-16T12:30:00"
  limit = 3
}

Invoke-RestMethod `
  -Uri "http://127.0.0.1:8000/post/recommendations/" `
  -Method Get `
  -Body $params
```

Example response:

```json
{
  "exp_group": "test",
  "recommendations": [
    {
      "id": 101,
      "text": "Post text",
      "topic": "tech"
    }
  ]
}
```

The `exp_group` field identifies whether the control or test model was used for the request.

## Experiment Models

The experiment assignment is based on the stable expression:

```text
MD5(user_id + "_exp_my_salt") mod 100
```

Values from `0` to `49` belong to the control group. Values from `50` to `99` belong to the test group.

Both groups use personalized topic sampling and a diversified candidate pool of up to 300 posts. The model then ranks candidates and returns the requested number of posts.

## Development and Testing

Start the API, then run the included client example:

```powershell
python test.py
```

For interactive testing, use Swagger UI at http://127.0.0.1:8000/docs.

## Notes

- Trained models, post datasets, notebooks, environment configuration, and virtual environments are excluded from Git.
- Trained model files and PostgreSQL credentials must be supplied outside the repository or restored when deploying.
- The database login and table names should be externalized through environment variables before production deployment.
