# Sovereignty scorecard

How much control a Canadian business keeps over its data and its model under three deployments. It is
based on official documentation read on 2026-12-29, not on testing: this project ran the two hosted
APIs only. The scores are one author's judgment and are not legal advice.

**Scores are for the deployment, not the vendor's nationality.** Cohere is a Canadian company, but its
hosted API runs in the United States, so it scores the same as Anthropic's on residency.

| Score | Meaning |
| --- | --- |
| 3 | You hold the control yourself |
| 2 | Available, but needs the provider's approval, a contract or your own build |
| 1 | Limited: the provider decides |

## Scores

| Criterion | Anthropic API | Cohere API | Cohere private deployment |
| --- | --- | --- | --- |
| Data residency | 1 | 1 | 3 |
| Retention and training use | 2 | 2 | 3 |
| Hosting options | 1 | 2 | 3 |
| Access controls | 3 | 1 | 2 |
| Model and operational control | 1 | 1 | 3 |
| Privacy and regulatory fit (PIPEDA) | 2 | 2 | 3 |

There is no total, because the criteria do not matter equally to every business.

**In short:** if data must stay in Canada or on your own systems, only the private deployment qualifies
of these three. If US processing is acceptable, the two APIs are close, and Anthropic documents
stronger access controls. The private deployment is [bought through Cohere's sales team](https://docs.cohere.com/docs/private-deployment-setup),
and you run it yourself.

## Evidence

**Data residency**

- **Anthropic API:** data is [stored in the US](https://privacy.claude.com/en/articles/7996890-where-are-your-servers-located-do-you-host-your-models-on-eu-servers), and by default requests may be processed in the US, Europe, Asia or Australia. Processing can be [limited to the US](https://platform.claude.com/docs/en/manage-claude/data-residency) for 1.1 times the price. There is no Canadian setting.
- **Cohere API:** servers are in [Google Cloud's US-Central region, with none outside the US](https://trustcenter.cohere.com/).
- **Private:** runs [on your own hardware or in your own cloud account](https://docs.cohere.com/docs/private-deployment-overview), so you choose the location. The data "never leaves your environment".

**Retention and training use**

- **Anthropic API:** inputs and outputs are [deleted within 30 days](https://privacy.claude.com/en/articles/7996866-how-long-do-you-store-my-organization-s-data), or kept up to 2 years if flagged as a policy violation. They are [not used for training by default](https://privacy.claude.com/en/articles/7996868-is-my-data-used-for-model-training). [Zero retention](https://platform.claude.com/docs/en/manage-claude/api-and-data-retention) is by arrangement, and some models restrict it (not Haiku 5.5, the one tested here).
- **Cohere API:** also [30 days, longer if flagged, with zero retention by approval](https://cohere.com/enterprise-data-commitments). You have to opt out of training in the dashboard.
- **Private:** Cohere [does not receive prompts or outputs](https://cohere.com/enterprise-data-commitments), but may receive some usage data, depending on the contract.

**Hosting options**

- **Anthropic API:** run by Anthropic. Claude is also offered through [Amazon, Google and Microsoft clouds](https://platform.claude.com/docs/en/manage-claude/data-residency#model-availability). I found no documented way to run the model on your own hardware; with [self-hosted Managed Agents](https://platform.claude.com/docs/en/managed-agents/self-hosted-data-and-access) the model calls still go to a provider.
- **Cohere API:** run by Cohere, with a documented route to a private deployment: the same SDK with [a different URL](https://docs.cohere.com/docs/private-deployment-usage).
- **Private:** your own cloud account or [on-premises, including air-gapped](https://docs.cohere.com/docs/deployment-options-overview).

**Access controls**

- **Anthropic API:** [workspaces with roles and scoped keys](https://platform.claude.com/docs/en/manage-claude/workspaces), [short-lived tokens](https://platform.claude.com/docs/en/manage-claude/workload-identity-federation) from your own identity provider, [your own encryption keys](https://platform.claude.com/docs/en/manage-claude/cmek) and an [activity log](https://platform.claude.com/docs/en/manage-claude/compliance-api).
- **Cohere API:** [two roles, Owner and User](https://docs.cohere.com/reference/teams-and-roles). Users can also create production keys once the team is approved.
- **Private:** the client is called with [a blank API key](https://docs.cohere.com/docs/private-deployment-usage), so access control is whatever you build around it.

**Model and operational control**

- **Anthropic API:** Anthropic sets retirement dates, with [at least 60 days' notice](https://platform.claude.com/docs/en/about-claude/model-deprecations) for public models.
- **Cohere API:** Cohere sets them, and [notifies customers by email](https://docs.cohere.com/docs/deprecations). No minimum notice is stated.
- **Private:** you [hold the model containers](https://docs.cohere.com/docs/single-container-on-private-clouds) and decide when to upgrade. You also supply the GPUs and operations, and old versions can [stop getting security fixes](https://docs.cohere.com/docs/deprecations).

**Privacy and regulatory fit (PIPEDA)**

- **What the law asks:** PIPEDA [does not prohibit processing outside Canada](https://www.priv.gc.ca/en/privacy-topics/airports-and-borders/gl_dab_090127/). You stay accountable, need comparable protection (usually by contract), must assess the risks, and must tell customers that foreign authorities may access their data.
- **Anthropic API:** a [published data processing addendum](https://www.anthropic.com/legal/data-processing-addendum) with 48-hour breach notice, audit rights and deletion terms.
- **Cohere API:** an addendum [on request](https://cohere.com/enterprise-data-commitments), so its terms are not checked here.
- **Private:** no transfer to Cohere, so [no addendum is needed](https://cohere.com/enterprise-data-commitments). You still have PIPEDA's other duties, and a cloud host is still a third party.

## Worth knowing

- **A fourth option may suit Canada better.** Cohere's [Model Vault](https://docs.cohere.com/docs/model-vault/regions) is run by Cohere on dedicated servers, offers a Canadian region, and keeps no prompts by default. Not every model is available there, and [generative models may have a waitlist](https://docs.cohere.com/docs/model-vault/standard/supported-models).
- **Trial keys are different.** Cohere's data commitments [cover paying customers only](https://cohere.com/enterprise-data-commitments), and it [asks trial users not to submit personal information](https://cohere.com/privacy). This project used a trial key with the eval set's test queries only.
- **Quebec adds a step.** A [privacy impact assessment](https://www.cai.gouv.qc.ca/protection-renseignements-personnels/sujets-et-domaines-dinteret/principaux-changements-loi-25) is required before personal information leaves the province.
- **The federal law may change.** [Bill C-36](https://www.parl.ca/legisinfo/en/bill/45-1/c-36) would replace PIPEDA's privacy rules. It was at second reading in the House of Commons on 2026-12-29, so PIPEDA still applies.
