# Sewing Machine Breakdown Prediction Technical decision note
W.A.R.P Priyantha

268480P

**Use case and architecture.** 

This project predicts sewing machine breakdowns in a garment factory
and writes work orders for mechanics. This uses AWS as the cloud platform so that training, the model registry, hosting and the
foundation model share one access system. A SageMaker pipeline trains and evaluates the model as
processing jobs on `ml.t3.medium`, because my aws account's ml.m5.large training job quota was 0, while ml.t3.medium processing jobs had a quota of 4
A separate GitHub Actions workflow deploys it, so training a model can never release it. The
endpoint is serverless, which has no cost while idle but answers the first call slowly.

**Registration and release criteria.** 

On 1,000 unseen synthetic rows a model needs recall of at
least 0.80, precision of at least 0.50 and ROC AUC of at least 0.85. Recall has the strict limit
relative to precision because a missed breakdown can stop a sewing line, which costs more than an extra inspection. The precision
limit keeps false alarms low enough for mechanics to trust the tool. In the local test the good
model scored 0.90, 0.62 and 0.96, and a model trained on shuffled labels scored 0.29, 0.11 and
0.35 and was rejected. A model that passes is registered as pending, and a person approves it.
The deployment script only selects approved versions. In the cloud run, version 1 scored recall _0.9044, precision 06240 and ROC AUC 0.9564, so it passed and I approved it.

**Foundation model safety.** 

The mechanic's name, emails, phone numbers and IDs are replaced
before any call to Bedrock. A Bedrock guardrail then checks for other names and blocks prompt attacks
and advice to defeat safety devices. The answer must be JSON with the exact fields, sensible
lengths, no personal data, no unsafe advice, and the priority set by the ML model. The language
model therefore cannot change the priority.In testing the guardrail missed a supervisor's name, so I added a pattern for names after job titles. Names written in other ways could still be missed. The checks reduce risk but cannot catch every unsafe
sentence, so a real deployment would keep a mechanic's review.

**Failure handling.** 

Calls have short timeouts and at most three attempts. If the guardrail or the
foundation model fails, or an answer is rejected, the user gets a fixed template marked for human
review. If the ML endpoint fails, the application stops and asks for a manual inspection, because
a guessed risk level would be unsafe.

**Rollback.** 

Every version stays in the registry. To roll back, run the deployment workflow with
the number of an earlier approved version. SageMaker keeps the current version serving until the
new one is ready. To verify, confirm that the endpoint uses the expected configuration, that the
smoke test returns LOW for a healthy reading and HIGH for a failing one, and that a signed call
succeeds. If the smoke test fails, the script restores the previous configuration.

**Limits.**
 
The data is synthetic, so the scores do not show how the model would perform on real
machines. The prototype has no drift monitoring or user interface.
