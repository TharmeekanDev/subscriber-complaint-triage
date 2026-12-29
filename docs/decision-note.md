# Technical decision note

**Architecture.** SageMaker Pipelines builds the classifier, Model Registry records approval, and a separate
GitHub Actions workflow deploys the approved package using short-lived OIDC credentials. The triage
application is a command-line client with IAM-signed calls, which avoids extra hosting cost.

**Training compute.** The new account had a zero quota for Training jobs, so training runs as a SageMaker
Processing step in the same pipeline, using the same container and gate.

**Foundation model.** The new AWS account had a Bedrock quota of 0 for text models, so the summary comes
from a model hosted by Groq, called through its API on the free tier (Google's free tier was refused). The Bedrock guardrail still screens input and output. Only
masked, synthetic text leaves AWS; free-tier terms may differ on data use, so real data would need a
paid or in-cloud service. The API key is read from an environment variable and never committed.

**Model.** Word and character TF-IDF with logistic regression, chosen by 5-fold cross-validation on the
training split only.

**Release criteria.** Billing recall >= 0.80, because a missed billing complaint affects a subscriber's money,
and macro F1 >= 0.75, so no category is badly served. Both live in `gate.json`. The candidate scored 0.83 and
0.91 on 46 held-out rows. Limits: the data is small and synthetic, and one billing error moves recall by
about 8 points. The test set was viewed during development (two earlier candidates failed), so these
scores are likely optimistic.

**Release.** A package needs manual approval before the workflow will deploy it, and the workflow checks that
the endpoint returns the approved `modelVersion`.

**Safety.** Structured identifiers are masked locally; names and addresses are anonymised by a Bedrock
guardrail before the classifier and foundation model see the text. Model output must match a strict schema
and pass checks for identifiers and unauthorised refund promises. The application takes no action on its
own. Masking is not perfect, so staff review remains necessary.

**Failure handling.** Short timeouts and two attempts per AWS call. Guardrail, classifier or model failure,
blocked content, invalid output or a score below 0.40 sends the complaint to human review. Only masked text
is stored.

**Rollback.** Dispatch the deployment workflow with the previous approved package ARN and `rollback_demo`
unchecked. Verify that the endpoint is `InService` and that a test call returns the previous `modelVersion`.
