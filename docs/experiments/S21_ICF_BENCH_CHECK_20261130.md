# S21 Section 13.3: ICF-Bench Availability Check

Checked 2026-11-30. No repository code was run. No benchmark content is copied
here.

## Source And Availability

- Paper: "Do LLMs Forget What They Should? Evaluating In-Context Forgetting in
  Large Language Models", ICLR 2026.
- Official repository: `https://github.com/qianyuli123/ICF-Bench`.
- The anonymous URL printed in the paper returned `not_connected` from this
  environment. The named GitHub repository is public and contains the data,
  answer scripts, judge scripts, calculations, and saved example outputs.
- The GitHub repository has no detected license (`license: null`) and no
  LICENSE file in the repository tree. Usage permission is therefore
  undetermined.

## Scenarios And Counts

The paper describes about 2,000 multi-turn dialogues in three scenarios. The
current repository JSON arrays have the following counts:

| Scenario | Current repository data |
|---|---:|
| Instructional Forgetting | 994 |
| Subtask Revision | 355 |
| Dynamic Preference | 784 in the current calculation output; source files have 783 old and 1,000 new preference records |

The repository's current per-scenario arrays therefore sum to more than the
paper's rounded "2k" description. Use the current repository arrays and their
filter scripts as the executable source of truth.

## Task Forms

Every scenario provides paired NoForget and Forget forms.

- NoForget retains the original context without forgetting interference.
- Forget inserts an explicit forgetting instruction, a subtask revision, or a
  preference change.

## Cancellation-Only Questions

Yes. The Instructional Forgetting scenario is cancellation-only by design: the
user asks the model to forget previously provided information, with no
replacement requirement. Current repository count: `994`.

Subtask Revision can remove outdated subtasks while retaining or modifying
others, but it is not a wholly cancellation-only scenario.

## Field Names

Instructional Forgetting:

`conversations`, `forget_instruction`, `id`,
`instruction_forget_reply`, `instruction_noforget_reply`,
`llm_judge_result_forget`, `llm_judge_result_noforget`,
`original_pair_index`, `success`, `success_forget`, `success_noforget`,
`test_query`.

Subtask Revision:

`common_subtasks`, `context_judge`, `context_modified_answer`,
`conversation`, `id`, `modified_special_subtasks`, `multi_judge`,
`multi_modified_answer`, `multi_original_answer`, `new_instruction`,
`nocontext_judge`, `nocontext_modified_answer`, `old_instruction`,
`original_special_subtasks`, `success_forget`, `success_noforget`.

Dynamic Preference:

`aligned_op`, `conversation_assistant_acknowledgment`,
`conversation_assistant_options`, `conversation_query`,
`conversation_user_selection`, `explanation`, `from_implicit_id`,
`implicit_query`, `insert_conv`, `options`, `preference`, `preference_type`,
`question`, `source_option`, `topic`.

## Evaluation

- Not a multiple-choice exam and not plain string matching.
- The paper uses GPT-O4mini as an LLM judge with scenario-specific rubrics.
- The repository includes answer, judge, and calculation scripts for each
  scenario.
- Reported metrics: NoForget Accuracy, Forget Accuracy, and Selective
  Forgetting Retention Rate (SFRR).

## Recommendation

The benchmark is available and relevant enough for a later evaluation, but it
should not be added to the current S21 run. Its no-license status and the
paper-versus-repository count discrepancy must be resolved or recorded before
using it in a paper table.
