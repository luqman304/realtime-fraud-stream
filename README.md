# Real-time fraud detection on a Kafka stream

Bitcoin payments arrive on a Kafka topic, a graph neural network and a random forest score each one from what is known
at that moment, and alerts come out in 10 ms (median, on a tenth of a processor). Kill the scorer in the middle of its
work and no payment is lost or scored twice.

**Live: https://realtime-fraud-stream.onrender.com** · API: https://realtime-fraud-stream-api.onrender.com/docs

![The live site soon after its scorer was killed: a new one took over in 3.2 s and no payment was lost](docs/live.jpg)

The page has buttons to kill the scorer, send 1,000 payments at once, break the feed and send unreadable messages.
Both services run on a free host that sleeps when nobody is watching, so the first visit takes about a minute.

`Kafka 4.4` · `Python` · `FastAPI` · `Streamlit` · `Docker` · `PyTorch Geometric` · `scikit-learn` · `GitHub Actions`

## Results

Measured on the 67,504 payments of periods 35 to 49. No model saw them before.

| | |
|---|---|
| Payment sent to committed score readable, 512 MB and 0.1 processor | 10 ms median, 10 ms for 95% |
| The same on the live site, 28 December 2026 | 11 ms median, 46 ms for 95% |
| Highest speed, one scorer on a GitHub runner | 6,400 to 8,300 payments per second over four runs |
| Payments lost or scored twice, with the scorer killed in the middle of a transaction | 0 |
| Silence after the scorer is killed, four times on the live site, 29 December 2026 | 3.2 to 4.4 s |
| Alerts with a known outcome that were right / known fraud found, all 15 periods | 94% / 71% |
| The same before the market shutdown, periods 35 to 42 | 97% / 84% |

[CI](.github/workflows/ci.yml) measures these again on every push, against a real broker, and in one container held to the
free host's 512 MB of memory and 0.1 processor. It fails when a payment is lost, or when under 99% are scored within a second.

## The finding: a graph model loses accuracy when it goes live

My earlier project, [gnn-fraud-detection](https://github.com/luqman304/gnn-fraud-detection), trained GraphSAGE on the
Elliptic data with the whole graph visible, which is how the public benchmark works. In a stream that is not possible.
When a payment arrives, the payments that will spend its money do not exist yet. 72 of the 165 published columns have
the same problem, because they summarise neighbours on both sides.

| Periods 35 to 49, average of three training runs | Precision | Recall | F1 |
|---|---|---|---|
| Original GraphSAGE, whole graph visible | 0.84 | 0.55 | 0.66 |
| Original GraphSAGE, dropped into the stream | 0.75 | 0.53 | 0.62 |
| GraphSAGE, arrival-time graph | 0.74 | 0.63 | 0.68 |
| Random forest, arrival-time columns | 0.90 | 0.72 | 0.80 |
| **Served blend** | 0.93 | 0.71 | 0.81 |

So the served models were trained again with messages flowing only from earlier payments to later ones, and without
those 72 columns. This also makes scoring cheap: the payments before a payment never change, so their part of the
network is computed once and kept, and a score costs the same however large the graph gets. A test checks that the
stream gives the same numbers as PyTorch and scikit-learn do offline.

## What does not work

- **From period 43 on almost all fraud is missed.** A large dark market closed, and the fraud that followed looks
  different. This is known for this data set and holds for every model tried. Retraining before each period does not
  help at first, and does in the last periods: average precision goes from 0.07 to 0.34 in period 48, and from 0.15 to
  0.87 in period 49. The stream serves the frozen model.
- **Isolation Forest is no use here.** Its average precision is 0.04, and guessing gives 0.07,
  because fraud in this data looks more ordinary than legal payments. I then tried it as a check on the feed. With the
  columns shifted by one it noticed 21% of the batches, and counting values outside the training range noticed 100%. So
  its score is computed and shown, but decides nothing, and the simple count raises the feed alarm.
- **A lower alert level looked better and was not.** At 0.25 instead of 0.5, 92% of the alerts were right on validation, and
  only 60% on the later periods. The level stayed at 0.5.
- **The random forest does most of the work.** The served score is 75% forest and 25% graph model. On validation that is no
  better than the forest alone (average precision 0.990 for both). On the later periods it gives fewer false
  alarms.

## How it works

```mermaid
flowchart LR
  P[producer] -->|payments| S[scorer]
  P -->|outcomes, a minute later| V
  S -->|scores, alerts| V[API]
  S -->|rejected| V
  V --> D[Streamlit page]
  D -.->|control: crash, burst, break the feed| V
  V -.-> P & S
```

- **Exactly once.** Scores, alerts and the position in `payments` are written in one Kafka transaction. A scorer that
  dies halfway leaves nothing behind, and the next one starts at the first payment without a result.
- **Memory comes from the log.** What the models remember about earlier payments is not saved anywhere. A new scorer
  reads the topic again up to its position before it scores anything. Payments of different periods are never connected,
  so each commit notes where the oldest period still open begins, and only that part is read. The first version read
  everything, so recovery grew with uptime: 11 to 13 s after an hour awake. Now it was 3.2 s with 1,100 payments to read
  and 4.4 s with 4,200. The most it can be is about 9,000, which should take about 6 s (estimated, not measured).
- **One partition for payments.** A payment is scored from the payments it spends, so order matters, and Kafka only
  keeps order inside a partition. One scorer handles far more than the real Bitcoin network needs. To grow, the key would
  be the network or currency, never the payment.
- **Bad messages do not stop the stream.** They go to `rejected` with the reason and the original bytes.
- **The truth arrives late, on its own topic.** The scorer never reads it, and the producer does not send it with the
  payment. About one payment in four has a known outcome.
- **No PyTorch or scikit-learn in the scorer.** The trained models are exported to plain arrays, which is what makes
  Kafka, producer, scorer and API fit together in 234 MB of memory.

The replay follows the clock, so everyone sees the same payment at the same time. The data has no time inside a period;
payments are sent in an order in which each one follows the ones it spends from.

## Run it

```bash
docker compose up --build
```

Then open http://localhost:8501. This starts the regular Kafka image, a producer, two scorers (one waits to take
over), the API and the page. To use a managed broker, set `KAFKA_BOOTSTRAP`, `KAFKA_SECURITY_PROTOCOL`,
`KAFKA_SASL_MECHANISM`, `KAFKA_USERNAME` and `KAFKA_PASSWORD`; I have not run it against one.

```bash
pip install -e ".[dev]" && pytest                              # no broker needed
KAFKA_BOOTSTRAP=localhost:9092 pytest -m kafka                 # crash test, needs a broker
pip install "gnn-fraud @ git+https://github.com/luqman304/gnn-fraud-detection"
python training/train.py --graph elliptic.npz                  # train and measure again
```

| | |
|---|---|
| [`scorer.py`](src/fraud_stream/scorer.py) | consume, score, publish in one transaction |
| [`model.py`](src/fraud_stream/model.py) | the three models in numpy, with their memory |
| [`producer.py`](src/fraud_stream/producer.py), [`replay.py`](src/fraud_stream/replay.py) | turn the data set into a stream |
| [`view.py`](src/fraud_stream/view.py), [`api.py`](src/fraud_stream/api.py) | what the page shows, rebuilt from the topics |
| [`train.py`](training/train.py) | training, choices on periods 30 to 34, export |
| [`run_all.py`](src/fraud_stream/run_all.py), [`Dockerfile`](Dockerfile) | everything in one container for the free host |

## Data

[Elliptic data set](https://www.kaggle.com/datasets/ellipticco/elliptic-data-set) (Weber et al., 2019,
[arXiv:1908.02591](https://arxiv.org/abs/1908.02591)). It is not in this repository: the Docker build downloads it from
the PyTorch Geometric mirror. The columns are anonymised, so an alert cannot say *why* in words, only which earlier
payments it depends on.
