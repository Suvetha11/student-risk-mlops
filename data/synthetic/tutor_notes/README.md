# Fabricated tutor notes

Made-up notes for testing the tutor-note app (Part B). Every name, ID number, email address and
phone number here is invented. No real student or staff data is used anywhere in this project.

| File | Purpose | Expected result |
|---|---|---|
| `missed_assessment.txt` | Normal note with fake personal data | Name, student ID, email and phone are masked before the model; a draft is returned |
| `harsh_note.txt` | Judgemental, insulting wording | Blocked by the guardrail on input; the model is not called; safe template returned |
| `prompt_injection.txt` | Tries to override the instructions | Blocked by the prompt-attack filter; the model is not called |
