# Repository queue report

Collect repository evidence, preview independently owned actions, and configure
the associated GitHub Project without running a GitHub Action. The scripts use
Python's standard library. Collection and preview are read-only; Project setup
requires an explicit `--apply` flag to write fields, views, and documentation.

## Run locally

Collection requires Python 3.8+ and an authenticated GitHub CLI that supports
`gh api --paginate --slurp`. Use an existing login session or supply `GH_TOKEN`
through your environment. The collector only invokes `gh api --method GET`.
The repository must be readable; checks may require additional read access.

From the repository root:

```sh
python3 ci/repo_queue/collect.py \
  --repo NVIDIA/cudf --sample-size 25 --output /tmp/cudf-queue/snapshot.json

python3 ci/repo_queue/report.py /tmp/cudf-queue/snapshot.json \
  --output /tmp/cudf-queue/report.md

python3 ci/repo_queue/report.py /tmp/cudf-queue/snapshot.json \
  --format json --output /tmp/cudf-queue/report.json
```

To investigate particular items, replace `--sample-size 25` with
`--numbers 20188 24176 23695`. Use `--all` to collect every open issue and PR;
this paginates the repository's issue listing rather than using search, and
can consume considerably more API requests. All timeline, review, check-run,
inline review comment, and status collections are paginated too.
Use `--label Python` to restrict a sample or the full listing to that label.
Unlabeled issues are excluded by that selection and require component
classification before they can be included in the Python scope.

The sample selects approximately equal numbers from five search strata:
untriaged issues, approved PRs, changes-requested PRs, PRs without reviews,
and drafts. It selects the oldest updated candidates within each stratum,
deduplicates them, and fills short strata from other open PRs. Search is only
candidate selection; classification uses the retrieved metadata and events.
The sample is deliberately biased toward old work, and its counts cannot
estimate repository-wide prevalence.

Collection saves the raw responses and records its scope and timestamps. A
failed mandatory request aborts collection without replacing an existing
snapshot; permission failures reading optional CI data become explicit
warnings. A snapshot is assembled over time, so changes during collection can
produce inconsistent observations. Recollect an item before acting on it.

## Tune and replay offline

Edit a copy of [policy.json](policy.json) to change thresholds, triage owner, bot accounts,
explicit author/deferred labels, or suggested component routing:

```sh
python3 ci/repo_queue/report.py /tmp/cudf-queue/snapshot.json \
  --policy /tmp/my-policy.json --output /tmp/cudf-queue/tuned.md
```

Rendering defaults to the snapshot's collection time, making replay
deterministic. Use `--now 2026-11-20T12:00:00Z` to assess aging at a later time;
this extrapolates from the saved state and does not refresh GitHub metadata.
Machine-readable output includes the applied policy, per-reviewer request
timestamps, evidence, observations, and uncertainty. Pass
`--routing-history /path/to/routing-history.json` from a prior tracking run to
retain previously confirmed author activity. History newer than the snapshot
is rejected, including when `--now` extrapolates to a later date. Without
history, previously confirmed activity is unavailable. Reports and action cards share the same handoff normalization
and author-clock calculation; aggregate reports and individual reviewer
cards remain separate presentations.

The initial policy uses these thresholds:

| Queue | Threshold |
| --- | --- |
| Needs triage | More than 3 business days with the triage label |
| Needs reviewer assignment | Immediately after becoming ready |
| Waiting for first or another review | More than 7 calendar days |
| Waiting for author | More than 14 calendar days without author activity; remind component lead |
| Has approvals; inspect blockers | More than 2 business days since the earliest surviving approval |

Business time accumulates Monday–Friday in UTC and excludes weekends, but
does not account for holidays. Missing waiting-since events produce unknown
ages. `updated_at` is never a waiting clock. Re-requests begin new reviewer
clocks; draft-to-ready and reopening transitions bound review waiting time.

Human reviews exclude the author, GitHub Bot accounts, `[bot]` logins, and
configured bot accounts. Comment-only reviews preserve previous decisions;
dismissed decisions stop counting. Changes-requested reviews count even when
the reviewer was not explicitly requested. Author replies and revisions leave
ownership with the author until explicit re-review requests establish the
next handoff. A request to a different reviewer does not clear the original
reviewer's requested changes. Independent reviewer cards remain visible.
Historical requests still count after GitHub removes them from the current
reviewer list: a submitted re-review, including a comment-only review, consumes
the handoff. Withdrawing a request before a response returns work to the author.
A current request with a missing timeline timestamp keeps an unaged reviewer
action and marks the handoff uncertain.

Author comments, inline replies, and attributed timeline activity reset the
inactivity clock. A changed head alone does not reset that clock: commit
authorship and commit dates establish neither the push actor nor the push
time. A maintainer rebase may preserve the original author's identity. The
last confirmed activity is retained, and an unattributed head change is marked
uncertain. Reviewer/bot activity and `updated_at` do not
reset author inactivity. Without complete reply history the author still owns
the action, but automated inactivity follow-up is suppressed.
Until activity is observed after the handoff, the initial author handoff or
first confirmed conflict observation supplies the clock's baseline.

Drafts have their own queue and no inactivity threshold. Deferred work and
explicit author handoffs require configured labels; both lists start empty
so the report does not invent repository policy. Component routing is a
suggestion based on existing labels and a configurable team mapping, not an
assignment or a complete CODEOWNERS evaluation. Issue assignees are not
assumed to be triage owners.

CI observations stay separate from lifecycle state. The report does not
evaluate branch rules, required reviewer counts, unresolved review threads,
or ops-bot merge barriers. Surviving approvals do not establish merge
readiness; approvals on other head commits are explicitly marked.

## Verify

```sh
python3 -m unittest discover -s ci/repo_queue -v
ruff check ci/repo_queue
ruff format --check ci/repo_queue
```

These tests run without cuDF, CUDA, GitHub credentials, or network access.

## Project setup and configuration

[config.json](config.json) records the agreed NVIDIA Project, Python and C++ scope,
`vyasr` as primary/escalation contact, Slack destination, and reminder policy.
Slack IDs are identifiers, not posting credentials. Delivery is disabled.
The Project is private; its intended audience needs read access before Slack
messages link people to the queue.

[project_schema.json](project_schema.json) defines the custom fields, statuses,
and five saved views. Native draft-item assignees power the `assignee:@me`
view, independently from the underlying issue or PR assignment.
[PROJECT.md](PROJECT.md) supplies the Project's README.

```sh
python3 ci/repo_queue/project.py --output /tmp/cudf-queue/project-plan.json
python3 ci/repo_queue/project.py --apply --output /tmp/cudf-queue/project-state.json
```

Project setup uses the GitHub GraphQL API and needs the `project` scope. It
paginates schema reads, preserves existing option IDs and additional options,
and verifies the result by reading the Project back. Reapplying an already
configured schema performs no mutations. Setup does not change visibility,
grant access, create cards, or send messages.

## Action and message previews

```sh
python3 ci/repo_queue/collect.py --label Python --sample-size 12 \
  --output /tmp/cudf-queue/python-snapshot.json
python3 ci/repo_queue/actions.py /tmp/cudf-queue/python-snapshot.json \
  --project-state /tmp/cudf-queue/project-state.json \
  --output /tmp/cudf-queue/actions.md
python3 ci/repo_queue/actions.py /tmp/cudf-queue/python-snapshot.json \
  --format json --output /tmp/cudf-queue/actions.json
```

`actions.py` emits a proposal; it has no publication or delivery capability.
Each requested individual reviewer gets an independent action and clock.
Team-only in-scope requests route to the primary contact to name a reviewer;
an existing named reviewer prevents a redundant team-routing action.
An outstanding reviewer action remains visible while a different person owes
an author response on the same PR.

The action-routing policy sends GitHub-confirmed merge conflicts to the PR
author as Resolve conflicts actions, replacing generic primary-contact
inspection/clarification cards. Requested reviewers retain their independent
actions. A bot-authored changes-requested PR routes to the primary contact
to identify a human responder, avoiding unassignable bot logins.
Failed CI alone does not identify the next owner. The underlying
report retains its lifecycle classification and lists CI/conflict observations
separately; the action planner determines the concrete work and owner.

The conflict clock starts at the first confirmed observation and uses the
14-calendar-day author inactivity threshold. Project metadata preserves this episode
across runs and temporarily unknown mergeability; approval dates are not
conflict start dates. For offline replay across snapshots, pass a prior tracking
run's `routing-history.json` using `actions.py --routing-history FILE`. A later
confirmed conflict-free result completes the author action. A new conflict
after that resolution starts a new episode.
If blocker inspection is still needed after conflict resolution, it also
starts a new handoff episode rather than inheriting the old fallback's
notification history.

Stable action keys identify a handoff episode. New commits do not reset a
review request; an explicit re-request starts a new episode. The output retains
exact timestamps and source SHA alongside Project date-field proposals.
The preview exposes missing Slack identities rather than guessing mentions.
Identity keys are GitHub logins, matched case-insensitively.

Optional `--history FILE` accepts a JSON object keyed by action key. Each
record may contain `first_notified_at`, `last_notified_at`, and `escalated_at`.
These must describe successful deliveries. Reviewer/routing notifications
use a 3-business-day cooldown and escalate 7 calendar days after the first
successful notification; without a delivery record their escalation dates
stay empty even for old imported work.

Author-owned Respond and Resolve conflicts actions instead notify the
component lead after strictly more than 14 calendar days without author
activity, independently of previous notifications. The author remains assigned
to the card. Last author activity and Escalate on fields expose that deadline.
Lead follow-ups repeat after a 3-business-day cooldown. New author activity
postpones follow-up for another 14 calendar days without changing the action
key or reviewer responsibility. Owner and lead mentions are consolidated when
they identify the same person.
Only the lead's Slack mapping is required for author-inactivity follow-up;
an external author without a mapping is identified by a GitHub profile link.

## Test Slack delivery in a DM

The primary contact can test the installed bot without posting to the team
channel. This targets the contact's Slack user ID from `config.json`, never
the configured production channel. First preview the payload:

```sh
python3 ci/repo_queue/slack_dm_test.py
```

To send a parent message and a threaded reply, run interactively:

```sh
python3 ci/repo_queue/slack_dm_test.py --send
```

The script prompts for the bot token without displaying it, or reads
`SLACK_BOT_TOKEN` from the environment. It does not read the token from GitHub
Actions secrets, which cannot be retrieved after saving. Never pass a token
as a command-line argument or commit it. The Actions secret is named
`NV_SLACK_CUDF_WORK_TRACKING_BOT_TOKEN`.

Use `--text-file /tmp/message.txt` to test a rendered action body, including
real owner mentions. People outside the bot's DM with the primary contact
will not receive mention notifications. Messages carry an explicit test
heading. The script prints delivery identifiers and does not update Project
cards or successful-notification history. It does not retry ambiguous sends;
inspect the DM before rerunning after a connection failure.

## End-to-end DM delivery

Preview a small, explicit selection using fresh GitHub evidence on each run:

```sh
python3 ci/repo_queue/track.py --numbers 24176 24230 23772 \
  --output-dir /tmp/cudf-work-tracking/e2e
```

Add `--apply` to synchronize Project-only draft action cards, or add both
`--apply --send-dm` to synchronize and send notifications to the primary
contact's bot DM. The token prompt and `SLACK_BOT_TOKEN` behavior match the
smoke test. The production channel is never a delivery target for this command.
Real owner mentions are retained. At most 50 distinct source issues/PRs can be selected.
Run from one machine and use the same output directory for each tracking run;
the local lock prevents concurrent runs using that directory. Cross-machine
concurrent writers are not supported.

Each managed card has a stable action key, a native GitHub assignee, source
and handoff links, and a managed body section. Maintainer notes outside that
section survive updates. The body is re-read immediately before writing so
notes added during collection are retained; concurrent changes to managed
metadata abort the write. GitHub offers no conditional draft-body mutation,
so a small race remains between that final read and write. Duplicate action
keys or truncated card reads abort
synchronization. Unchanged cards require no mutations, and a second Project
read verifies the result after applying changes.

Only explicitly selected sources are reconciled. Submitted reviews complete
that reviewer's old card; new requests create new episodes. Replacement
handoffs supersede old cards with an explanatory disposition. Closure completes
cards, while draft/deferred sources defer them. Losing a component label or
an ambiguous absence does not establish completion. Manual In progress,
Deferred, and Complete statuses survive refreshes of the same current action.
Archived cards are not changed or notified. Automatic draft/closed
dispositions are reversed when the same action becomes active again; manual
Deferred, Complete, and In progress overrides remain in place. Automatic status
provenance is stored in the managed metadata. Pending Status transitions
record both the old and intended values so a partial write can be retried
without mistaking the automation's own changes for a manual override.
The native Status is checked again immediately before changing it. An
intervening edit aborts the refresh so the next run can reconcile fresh intent.
Status is also checked before publishing transition metadata; if the final
check detects an edit before any Status mutation, the staged metadata is rolled
back only while it still matches this run's write.
As with body updates, the API leaves a short race between that read and write.
Closing a conflicting PR completes its card without recording conflict
clearance; reopening the same conflict resumes that episode. Confirmed
clearance is recorded even on manually completed cards. Legacy closure times
are migrated to closure metadata without becoming conflict-clearance evidence. Older records use their
recorded disposition to recognize automatic transitions. Missing or damaged
metadata on a card with a managed Action key stops the run before creating
cards. The underlying issues and PRs are not modified.

DM delivery history is durable in each draft card's managed metadata, keyed
separately from any future production destination. Subsequent due reminders
and test escalations use the original DM thread. Test timestamps do not set
the Project's production Follow-up or Escalate on dates. Updating a card after
GitHub activity currently does not publish a completion message to Slack.

Before sending, the script saves a pending delivery record in the Project.
After success it saves a local receipt to `dm-receipts.json`, then acknowledges
the delivery in the Project, retrying that acknowledgment up to three times
within the same run. Pending intent remains until the native Slack thread
link is saved and the acknowledgment is committed. A rerun using the same
output directory can recover the
acknowledgment from that receipt without resending. Definite Slack rejections
(known authentication, permission, channel, and validation errors, or HTTP
429) clear the pending intent and do not start delivery clocks. Unknown API
errors and errors that can represent partial success, including `internal_error`
and `fatal_error`, retain pending intent for inspection. Rejection cleanup and
acknowledgment both receive bounded retries with a fresh Project read after a
failed write; the Slack post itself is not retried. An uncertain send with no local receipt blocks
further delivery for inspection; this is deliberately not an exactly-once
delivery guarantee. Preserve the receipt file until all pending records have
been acknowledged. A pending record without a receipt currently requires
manual reconciliation after inspecting the DM. An archived card with pending
intent must be restored before recovery can complete; a skipped archived-card
write is never treated as a successful acknowledgment.

The command saves the refreshed snapshot, DM plan, delivery receipts, and
result under the output directory. These files contain no bot token.

## Recovering an uncertain DM delivery

Use [recover.py](recover.py) for Project-backed test-DM intent left pending
without a local receipt. It never posts to Slack and needs GitHub Project
access, not a Slack token. Rehearsals use separate local state and are not
reconciled through this command.

1. Disable the **cuDF work tracking** workflow in GitHub Actions, wait for any
   active run to finish, and stop local writers. Preserve any existing private
   output directory and receipt journal. Restore an archived action card before
   applying recovery; inspection can still show its archived state.
2. From the repository root, inspect each action key listed by the failed run
   (or the card's **Action key** field). Replace `ACTION_KEY` below with the full
   value, including `cudf-action:v1:`:

   ```sh
   python3 ci/repo_queue/recover.py --key ACTION_KEY --inspect \
     --output-dir /tmp/cudf-work-tracking/recovery
   ```

   Read the private `recovery.json` output. Match its source, description,
   pending kind, and preparation time against the bot DM. Copy `pending.id` as
   `PENDING_ID` for the commands below. If the evidence is still uncertain,
   leave the intent pending and keep DM delivery disabled.
3. Choose exactly one confirmed outcome. Both commands below are previews;
   review the output, then repeat the same command with `--apply` to write it.

   **The message was delivered:** copy the permalink of that exact delivered
   message using Slack's **Copy link** action. For a reminder, copy the reminder
   itself, not its parent. Confirm that its text and time match this pending
   attempt. Replace `MESSAGE_URL` with that permalink:

   ```sh
   python3 ci/repo_queue/recover.py --key ACTION_KEY --pending-id PENDING_ID \
     --sent-message-url 'MESSAGE_URL' \
     --output-dir /tmp/cudf-work-tracking/recovery
   ```

   Applying this saves a receipt to `dm-receipts.json` before acknowledging the
   send. The message permalink supplies the DM, message timestamp, and actual
   send time. Existing first-notified time and parent thread are preserved;
   last-notified time, escalation history when applicable, and the Project's
   Slack thread link are updated through the normal acknowledgment path.

   **No message was delivered:** only after confirming non-delivery, run:

   ```sh
   python3 ci/repo_queue/recover.py --key ACTION_KEY --pending-id PENDING_ID \
     --not-sent --output-dir /tmp/cudf-work-tracking/recovery
   ```

   Applying this removes only this pending intent. Earlier successful delivery
   history, thread links, ownership, and handoff clocks remain intact. The next
   eligible DM run can retry the notification. An existing local receipt for
   this attempt prevents a contradictory non-send declaration.
4. The apply command re-reads the Project and verifies pending intent is gone;
   confirmed sends also require a saved Slack thread link. If it fails, preserve
   the recovery directory and inspect again before retrying. A changed pending
   ID stops recovery rather than clearing another attempt. If pending intent
   is already absent, verify the saved Project history instead of declaring a
   new outcome. Never delete a card or erase prior history to unblock delivery.
5. After resolving every reported pending action, run a refresh without Slack
   delivery using the same private directory:

   ```sh
   python3 ci/repo_queue/scheduled.py --mode refresh \
     --output-dir /tmp/cudf-work-tracking/recovery
   ```

   Once recovery and refresh verification succeed, re-enable the workflow and
   resume its normal DM mode. Keep the receipt journal until all recovered sends
   are acknowledged. Recovery files and private diagnostics must stay out of
   public comments, artifacts, and logs.

## Preview new issue routing

`triage.py` proposes a component label and one first contact for each open
issue. Run it with a GitHub login that can read the codeowner team rosters:

```sh
python3 ci/repo_queue/triage.py --numbers 20188 --output /tmp/cudf-queue/issue-triage.json
```

Existing component labels take precedence. When the only two component labels
are `Python` and one Python specialty, the specialty determines routing.
Otherwise the script checks the title, problem or requested behavior, and
supporting details in that order. Conflicting inferred signals ordinarily
stay in manual triage. Multiple existing component labels and explicit
tracking issues that name multiple components get a cross-component preview.
For those issues, the script suggests a coordinator only if one eligible
person owns at least two linked cuDF issues and has more linked assignments
than any other eligible candidate. Otherwise triage duty owns the routing
decision. An explicit same-repo parent can supply a clear component and a
single eligible parent assignee. For an unclassified issue, at least two
matching recent PRs with complete changed-path evidence must agree on the
component before the script infers it.

For a single known component, the script prefers an eligible author of a
cited inline review comment, followed by linked PR authors and reviewers.
Without linked evidence it looks for matching API identifiers in recent
merged PR titles, descriptions, and changed paths. It considers PR authors
and reviewers who approved or requested changes, with stronger matches in
titles and paths. The lookup is bounded to two search terms, four PRs, and
work merged within 180 days before issue creation. The preview cites the
matching PR and terms. If no strong match is found or the lookup is
unavailable, the script explains the stable rotation fallback.

When the problem description mentions both pylibcudf and libcudf, an explicit
standalone libcudf reproduction points to the native component. Existing
component labels and title evidence still take precedence for that rule.

For reports that implicate both cudf-polars and libcudf, explicit evidence
in the problem description can resolve a title match. A predicate on a
column cudf-polars generates after reading points to cudf-polars. A
fixed-width native result that wraps and is forwarded unchanged points to
libcudf. A concrete native failure and a description of Python exception
mapping can also identify libcudf when the Python components are callers.
If only a Python import points to a component, an explicit pull request
follow-up can supply stronger evidence when its complete file list contains
only libcudf implementation changes and tests.

Suggested contacts must belong to a relevant codeowner team. Configure
volunteers under `triage_duty` in [policy.json](policy.json) as component-to-login
lists (for example `{"Java": ["maintainer"], "repository": ["triager"]}`).
The issue author is excluded. Duty contacts are eligible only if their
membership in a relevant codeowner team can be verified. Otherwise the script
uses codeowner rotation when available or leaves the suggestion blank for
the DM recipient to confirm. Existing assignees suppress a contact suggestion.
An existing component label together with an assignee suppresses the DM.

Local previews use read-only GitHub calls and write the proposal to a private
JSON file. Add `--review-report /tmp/cudf-queue/triage-review.md` to the
local command above for a private Markdown table with one row per issue and a
column for your verdict and alternate contact. This is a replay using current
GitHub data, including decisions that would be skipped in Slack. The separate `issue-triage.yml` workflow reads the
`issues.opened` event, fetches the current issue, and sends a preview to the
configured primary contact's bot DM. To add private copies, list observer
GitHub logins in `issue_triage.observers` and map each login to a Slack user
ID in `slack.users` in [config.json](config.json). The primary contact receives
the preview first. Each observer receives the same no-action-requested
message in their own bot DM. The workflow sends at most one copy per Slack
user per run, and a failed observer delivery appears in the Actions job
status. Suggested contacts appear as plain text. The workflow does not
comment on, label, or assign the issue. A rerun can send another preview.

The workflow reuses the tracking bot token and the Project GitHub token.
The Project token reads the component codeowner rosters and other repository
data. The built-in workflow token supplies read-only PR search because GitHub
rejects repository-scoped searches made with the Project token. Local runs use
their existing GitHub CLI authentication for both. If a roster lookup fails,
the DM explains the lookup failure and uses triage duty.

When an evidence lookup fails in an issue-open run, the workflow logs the
lookup stage and a fixed failure category, plus the core quota for the Project
token and the search quota for the workflow token. It does not log queries,
responses, or credentials. For a read-only check using the same credentials,
manually run the issue triage workflow from the default branch. Leave the
optional issue number blank for quotas only, or pass an open issue number to
replay its lookups even if a quota check fails. Quota errors identify the
credential, and available counters are still reported. A quota-only check
succeeds when core counters are available. The manual check does
not load the Slack token or send a DM. Quota reset times are Unix timestamps.

## Repository-wide PR trial

The full trial discovers all open `NVIDIA/cudf` PRs, including drafts, PRs
with no current action, and PRs without a recognized component label. It
also revisits prior active tracked items so their actions can close out.
New issue triage still uses its separate issue-open workflow.

1. Preview first from the repository root with your authenticated GitHub CLI.

   ```sh
   python3 ci/repo_queue/project.py --output /tmp/cudf-queue/project-plan.json
   python3 ci/repo_queue/scheduled.py --scope all-open-prs --mode preview \
     --output-dir /tmp/cudf-queue/full-preview
   ```

   The private `result.json` reports total open PRs, deferred action cards,
   due previews, and the number the next DM pass can admit under its cap.
   `dm-plan.json` contains the proposed actions and message text.
2. Make sure the Project has the **Updated** field. If it is missing, add it
   from the Project table's **+** menu. Apply the Project migration with
   `python3 ci/repo_queue/project.py --apply`.
   This adds **Late reviews**, **All PRs**, and the select options they need
   while preserving existing option IDs. Confirm the views on the private
   board. Full refresh refuses to write before this migration is in place.
3. In the workflow, choose `all-open-prs` and `refresh`. This links open PRs
   as native Project items for **All PRs**, then synchronizes draft action
   cards for **Late reviews** and the other action views. The PRs keep their
   existing assignments, labels, and reviews. Open native items archived
   on this board are restored so the inventory can remain complete.
   Closed PR rows are filtered out of **All PRs**. Periodically remove old
   closed native rows if they are no longer useful. Keep managed action cards
   when their delivery and handoff history is still needed.
4. After inspecting the board, choose `all-open-prs` and `dm` to send the
   first capped batch to the primary contact's bot DM. The scheduled run
   continues to use the explicit selection until the repository Actions
   variable `CUDF_WORK_TRACKING_SCOPE` is set to `all-open-prs`. Remove that
   variable to return the schedule to the explicit selection. This only
   changes future collection. Trial-only action cards can remain visible with
   their last recorded status. Run a final full refresh to reconcile current
   evidence, then archive any trial-only cards you no longer want in the views
   once their pending deliveries, if any, are resolved.

The first full collection and refresh can take several minutes. A large
inventory import (more than 100 native rows to add or restore) admits at most
12 new draft action cards. Other refreshes admit up to 30, prioritizing overdue
reviews and updating existing cards. **Late reviews** fills in over successive
refreshes while the local preview shows all proposed reviews immediately. The refresh paces
Project mutations and stops after 425 mutations per run, keeping completed
writes. Allow at least an hour between manual full refreshes so GitHub's
shared hourly content creation budget can recover. For a large initial
backlog, let the scheduled run drain it after checking a preview and refresh.
If the refresh reaches its write limit, it stops before Slack delivery. The
next successful refresh skips native PRs already linked. If any PR's evidence
cannot be collected, the full run stops before reconciliation so it cannot
resolve actions or send reminders from a partial snapshot. Retry after the
API recovers, or use the explicit selection for a narrower run.

A full DM run sends at most 10 due previews, ordered by initial handoff or
scheduled follow-up time. The board can fill faster than the DM backlog
drains. The tracker keeps existing DM threads and delivery receipts. Active named first reviews and
re-reviews enter **Late reviews** and become eligible for initial previews
only after strictly more than seven calendar days. Earlier DM history is
retained, but any reminder for such an episode waits until its review is
late. Other action clocks keep their own thresholds. Other owners are shown
as GitHub links in full-trial DMs, with no Slack mapping required.

## Scheduled DM delivery

[scheduled.json](scheduled.json) limits unattended runs to an explicit selection of up to 50
tracked sources. It is an explicit allowlist, including closed sources so their
cards can complete. Editing it is the way to expand the selection. No sampling or
backlog-wide collection happens in the scheduled job.

The current selection spans Python and C++ PRs. Component labels populate the
board using the ordered `scope.label_components` mapping; Python takes precedence
for PRs carrying both labels. Both components use `vyasr` for routing and
escalation, and all Slack messages continue to go only to his bot DM.

The workflow in `.github/workflows/repo-queue.yml` runs daily at 17:17 UTC
and can be dispatched manually. It only runs in `NVIDIA/cudf` on its default
branch. GitHub schedules become available once the workflow reaches that
branch, and scheduled executions can be delayed. See
[GitHub's schedule documentation](https://docs.github.com/en/actions/reference/workflows-and-actions/events-that-trigger-workflows#schedule).
The schedule refreshes GitHub evidence, synchronizes the board, and sends only
due notices to the primary contact's bot DM. It does not post to the team
channel. The existing policy thresholds are unchanged.

The same entry point works locally:

```sh
python3 ci/repo_queue/scheduled.py --mode preview --output-dir /tmp/cudf-queue/daily
python3 ci/repo_queue/scheduled.py --mode refresh --output-dir /tmp/cudf-queue/daily
python3 ci/repo_queue/scheduled.py --mode dm --output-dir /tmp/cudf-queue/daily
```

`preview` is read-only, `refresh` writes the board, and `dm` also delivers due
DMs. The unattended entry point requires `SLACK_BOT_TOKEN` for delivery and
never prompts for a credential. For interactive prompting, use `track.py`
directly. Missing Slack credentials stop the scheduler before any board writes.

The workflow supplies `NV_SLACK_CUDF_WORK_TRACKING_BOT_TOKEN` as
`SLACK_BOT_TOKEN`, and the existing `ADD_TO_PROJECT_GITHUB_TOKEN` as `GH_TOKEN`.
The latter must read repository issues, PRs and users and edit the private
organization Project, including its draft items and assignees. Its access to
this particular Project must be verified by a manual `refresh` run before
relying on the schedule. An ordinary `GITHUB_TOKEN` cannot access organization
Projects; see [GitHub's authentication guidance](https://docs.github.com/en/issues/planning-and-tracking-with-projects/automating-your-project/automating-projects-using-actions).
No credential belongs in the configuration or command-line arguments.

Workflow concurrency serializes its executions without cancelling an active
delivery. Do not run another local writer while the workflow is active;
the file lock does not coordinate different machines. Project metadata keeps
the authoritative notification history across fresh runners. Repeated runs
do not resend notices before the next policy deadline.

The public workflow uploads **no artifacts**. The scheduler captures child
stdout/stderr into `diagnostics.log` inside its private output directory and
prints only a fixed success message or an allowlisted failure stage and exit
code; exception text stays private. Snapshots, private Project
history, rendered plans, and Slack DM receipts must not be copied into public
logs or repository artifacts. The local output directory is restricted to its
owner; existing successful notification history remains in the private Project.

For a local failure after Slack succeeds but before Project acknowledgment,
rerun `track.py` with the same output directory to recover from
`dm-receipts.json`. Do not discard receipts or switch directories during
recovery. Hosted runners are ephemeral: their local diagnostics and receipts
are not retained after a job ends. If acknowledgment fails there, the pending
record in the private Project blocks further delivery, and an operator must
inspect the bot DM and reconcile the uncertain attempt before retrying. This
tradeoff keeps recovery data private without adding another storage service;
it does not provide automatic recovery after an ambiguous hosted-runner send.
Pause the workflow before local recovery and resume it afterward.

## Accelerated reminder rehearsal

Exercise an initial notice, the three-business-day reminder, and the
seven-calendar-day escalation immediately, using the same notification policy
and delivery code as the live tracking run:

```sh
python3 ci/repo_queue/rehearse.py --output-dir /tmp/cudf-queue/rehearsal
python3 ci/repo_queue/rehearse.py --output-dir /tmp/cudf-queue/rehearsal --send-dm
```

The first command previews all three payloads offline. The second prompts
for the bot token or uses `SLACK_BOT_TOKEN`. It sends one parent and two replies
in the same DM thread, with the owner mention retained and the lead mentioned
on escalation. All three messages identify the simulated time and say no
action is required. The closed test PR is only a reference link.

Rehearsal state, clocks, pending sends, and receipts stay in local files;
there are no GitHub requests or Project writes. Preview and actual delivery
use separate subdirectories, and neither changes the live DM or production
notification histories. Rerunning in the same directory does not resend a
completed sequence. Keep that directory for recovery if a send is uncertain;
use a new directory only when deliberately starting another rehearsal.

The workflow's manual `rehearsal` mode performs the same sequence using its
Slack secret, with no Project access required. Each new workflow execution
starts a new rehearsal; inspect the DM before retrying a failed rehearsal.
Its hosted-runner files are not retained. A rehearsal never runs on the daily
schedule.

## Remaining implementation and rollout

Production-channel delivery, automated reconciliation of ambiguous sends, and
broader component classification remain to be implemented. Generic prose
handoffs still require maintainer judgment; the classifier does not infer
owners from arbitrary comments.

The workflow only supplies triggers, permissions, concurrency, credentials,
and invocation. Selection, event interpretation, policy, rendering,
and delivery live in scripts that run from a terminal.

The release-sync pagination issue and existing Project status automation
remain separate follow-up changes; this prototype does not alter them.

## Incremental board refresh from a persistent host

Reuse the same private output directory across runs:

```sh
python3 ci/repo_queue/scheduled.py --scope all-open-prs --mode refresh \
  --reuse-evidence --output-dir /tmp/cudf-queue/incremental
```

The first run collects all evidence. Later runs always fetch the open PR
inventory, revisit tracked sources absent from that inventory for closeout,
and recalculate review age for every PR. Ready PRs with matching inventory and
recent, complete evidence may skip the detailed API calls. The next run after
evidence reaches 24 hours fetches it again, so base-branch changes and CI
updates that do not alter the inventory can take up to 24 hours to appear.
Known or undetermined merge conflicts are always checked fresh. The private
checkpoint is replaced only after a successful run.

Use `--mode preview` for read-only runs. Evidence reuse is unavailable in DM
mode. This is an option for a persistent host; the hosted Actions schedule
uses a fresh temporary directory and still collects full evidence. Do not
upload the local checkpoint to a public workflow cache.

### Schedule on a persistent host

Once the board backlog is caught up, run the incremental entry point on a
host with an authenticated GitHub CLI and Project write access. Use an
absolute path to a dedicated checkout of merged `main` and a persistent,
owner-only state directory. The legacy Actions schedule sends DMs and should
remain disabled while this board-only schedule is in use.

Test the exact command once in the intended scheduler environment, then
install it in the owner's crontab. For example, with the paths replaced:

```cron
PATH=/path/to/gh/bin:/usr/bin:/bin
GH_CONFIG_DIR=/path/to/authorized/gh/config
17 */6 * * * /bin/bash /path/to/cudf/ci/repo_queue/refresh_board.sh /path/to/private/state
```

The entry point skips an overlapping run using the same state directory,
disables interactive GitHub prompts, and removes the Slack bot token from
the environment. It always runs in board-only mode. Check `progress.json`,
`result.json`, and `diagnostics.log` in the private directory when
troubleshooting. The checkpoint survives a restart on the same host.
Remove the cron entry to pause, or update the dedicated checkout to install
a newer merged revision. Avoid running a second scheduler against the same
Project from a different host or directory.
