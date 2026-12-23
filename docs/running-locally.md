# Running and testing locally

This runs the web page and the API on your own computer. You get the **Digital Ink** page: a try-out,
"Digital Interactive Writing" (toolbar and writing surface) and the API description. The page itself is
in Dutch, so the Dutch button labels are quoted below.

## What you get

The models are **not** in this repository. Without models only **Vormen** (shapes) works: lines,
circles, rectangles, solids and more. The other scripts (mathematics, Latin, French, Arabic, Chinese)
need model packages, see [With your own models](#with-your-own-models).

## Requirements

- [Node.js](https://nodejs.org/) 24 or newer (`node --version`)
- Git

## Install

```bash
git clone https://github.com/abuyasin12/AstroInk.git asterink
cd asterink
npm install
cd service
npm ci
```

## Start

In the `service` directory.

macOS, Linux or Git Bash:

```bash
DEMO_PER_MINUTE=30 node src/server.ts
```

Windows PowerShell:

```powershell
$env:DEMO_PER_MINUTE = "30"
node src/server.ts
```

Then open <http://localhost:8080>. Stop with Ctrl+C.

- `DEMO_PER_MINUTE` enables the try-out on the page. Without it the **Herken** (recognize) button does not work.
- Without `DATABASE_URL` everything is kept in memory and lost when you stop. The message
  `DATABASE_URL not set` is therefore normal.
- Choose another port with `PORT`, for example `PORT=3000`.

## Test

### Automated tests

```bash
# in the root directory: recognition core and output
npm test
npm run typecheck

# in the service directory: the API
npm test
```

### In the browser

1. Choose **Vormen** (shapes).
2. Draw a circle or a rectangle.
3. Press **Herken** (recognize). You see the recognized shape with probabilities, and the clean shape over your sketch.

### The API

While the server is running (Git Bash, macOS or Linux):

```bash
curl http://localhost:8080/healthz
curl http://localhost:8080/v1/scripts
curl -X POST http://localhost:8080/v1/demo/recognitions \
  -H "Content-Type: application/json" \
  -d '{"script":"shapes","strokes":[{"id":"s1","points":[{"x":10,"y":10,"t":0},{"x":100,"y":12,"t":100},{"x":200,"y":11,"t":200}]}]}'
```

The other calls under `/v1` need a key. Choose a key and give the server its SHA-256:

```bash
KEY=test-key
HASH=$(node -e "console.log(require('crypto').createHash('sha256').update(process.argv[1]).digest('hex'))" "$KEY")
DEMO_PER_MINUTE=30 API_KEYS="test=$HASH" node src/server.ts
```

In a second terminal:

```bash
curl -X POST http://localhost:8080/v1/recognitions \
  -H "Authorization: Bearer test-key" -H "Content-Type: application/json" \
  -d '{"script":"shapes","profileId":"p-test","strokes":[{"id":"s1","points":[{"x":10,"y":10,"t":0},{"x":200,"y":12,"t":200}]}]}'
```

## With your own models

Put each model package in its own subdirectory with a `manifest.json` and the model files, and point the
server at the parent directory:

```text
my-models/
  math-offline/
    manifest.json
    encoder0.onnx
    decoder0.onnx
    vocab.json
```

```bash
MODELS_DIR=/path/to/my-models DEMO_PER_MINUTE=30 node src/server.ts
```

In PowerShell: `$env:MODELS_DIR = "C:\path\to\my-models"`. At start-up the server lists the scripts it
found. A model's license is in its `manifest.json`; check it before you use the model.

## With Docker and PostgreSQL (optional)

Needed if you want to keep data. Create `service/.env` (do not commit it):

```ini
POSTGRES_PASSWORD=choose-a-password
API_KEYS=
MODELS_DIR_HOST=/path/to/my-models
```

`MODELS_DIR_HOST` may be an empty directory; then only shapes work.

```bash
cd service
docker compose up -d --build     # page on http://localhost:8095
docker compose logs -f           # follow the logs
docker compose down              # stop; add -v to delete the database as well
```
