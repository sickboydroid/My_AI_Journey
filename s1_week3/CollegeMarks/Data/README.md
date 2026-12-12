# WhatsApp marks dataset

## Simplified dataset

[marks_simple.parquet](marks_simple.parquet) and [marks_simple.csv](marks_simple.csv) have the same 1,166 rows, with one row per student and subject result. The four main mark columns are `total` (100), `endterm` (50), `midterm` (26), and `internal` (24).

`internal_assignment`, `internal_quiz`, and `internal_attendance` are optional breakdowns of internal marks. Use the `internal` column for the published subtotal. The available breakdown can be partial or from an earlier release. DBMS Section A records assignment out of 10, quiz out of 10, and attendance out of 4. OOP Section A and Software Engineering Section B record attendance marks out of 10. The Discrete Mathematics quiz maximum is unspecified in the supplied sheet. Attendance percentages remain in the detailed dataset.

- `total_basis` and `internal_basis` distinguish `reported` from `calculated` marks. The Section A Software Engineering total adds two values from the latest supplied December sheet, the endterm and combined midterm/internal subtotal. Its separate internal mark is blank because the standalone midterm came from an earlier sheet. C Programming Theory internal is the compiled total minus the two exam marks where all three are available and the remainder is within 0–24.
- Labs with a published mark out of 100 use the `total` column. Their individual lab components remain in the detailed dataset. The simplified version applies the requested 50-point endterm scale to the standalone math photo, which has no printed maximum. Both conflicting math marks remain blank.
- Empty cells mean the mark could not be established. Reported zeros stay zero. `result_status = draft` identifies the tentative Section A EDC results. `assessment_group` can be matched to the prefix of `assessment_id` in the detailed dataset for row-level source references.

### Enrollment lookup

[enrollment_lookup.csv](enrollment_lookup.csv) maps the existing `student_id` values to 134 enrollment numbers and 126 file-local math photo rolls. Join it on `student_id` when you need enrollment numbers. `photo_roll_number` is a three-digit display of the short handwritten ID. The standalone photo provides no confirmed full enrollment numbers.

```python
import pandas as pd

marks = pd.read_parquet("marks_simple.parquet")
enrollments = pd.read_csv("enrollment_lookup.csv", dtype=str)
marks_with_enrollments = marks.merge(
    enrollments, on="student_id", how="left", validate="many_to_one"
)
```

## Detailed extraction

This dataset contains 3,794 numeric marks, 193 attendance percentages, and 57 score rows with a missing or unresolved value. It covers ten course and lab labels. It uses 29 source files and draws on both WhatsApp transcripts to identify assessments and verify which releases superseded earlier copies.

## Files

| File | Contents |
| --- | --- |
| [marks.parquet](marks.parquet) | Typed dataset for Python and other analysis tools. |
| [marks.csv](marks.csv) | The same 4,044 rows in CSV format. |
| [sources.csv](sources.csv) | Source index for both archives and both standalone attachments. Includes filenames, WhatsApp post times and line numbers where available, and inclusion decisions. |
| [review.csv](review.csv) | Conflicting handwriting, crossed-out entries, unclear scores and confirmed discrepancies between published totals and their components. |

## Which score was kept

Each student and assessment has at most one row. Where the same score was reposted, the latest supplied revision takes precedence. If a sheet includes both a total and an adjusted total, the adjusted total is used when present. The Section B OOP Lab workbook was superseded by the final screenshots, which changed 10 marks. The Section B OOP chat scores were superseded by the final sheet posted on 30 November. The Section A OOP recheck additions are reflected in the later PDF. Earlier copies are identified in the source index.

A source can still contribute an assessment component that is absent from a newer release. The Section A DBMS final sheet supplies the final internal total, while the earlier breakdown supplies separate quiz, assignment, and attendance marks. The Section A Software Engineering midterm image supplies the standalone midterm mark. The December photo supplies the endterm and combined midterm/internal subtotal. The combined subtotal includes the midterm.

The Section A EDC sheet was posted as tentative, so its 268 rows carry `release_status = draft`. The latest supplied Section A Software Engineering and OOP Lab images precede messages about further uploads or possible changes. Those later files were absent from the exports. Section B Software Engineering uses the latest supplied result PDF, including its adjusted values. Possible further rechecks mentioned in chat had no revised sheet attached.

## Fields

| Columns | Meaning |
| --- | --- |
| `student_id` | Pseudonym for grouping rows. Explicit enrollment numbers and clearly matched suffixes from the section sheets share a pseudonym. The standalone math photo has its own IDs because it only shows short roll numbers. |
| `course_key`, `course_name`, `course_code`, `reported_course_code` | Stable label, readable name, timetable code where available, and any section-specific code printed on the marks sheet. |
| `section`, `academic_year`, `intake_year`, `semester`, `term` | Course and cohort details where established. `academic_year` is the calendar year of the supplied records. `intake_year` comes from the enrollment prefix. |
| `assessment_id`, `component` | Assessment identifier and column type, such as `midterm`, `endterm`, `internal`, `lab_total`, or `course_total`. |
| `unit`, `score`, `max_score`, `score_fraction` | Points or percent, source value, known maximum, and score divided by that maximum. A fraction is available only when both inputs are known. The math photo, Section B math quiz, and Section A OOP Lab component columns lack confirmed maxima. |
| `score_status`, `release_status` | Whether the score is reported, blank, absent, unavailable, unclear, or conflicting, plus the publication status of its source. A zero printed on the sheet is stored as zero. Nulls appear as empty cells in CSV. |
| `reported_grade`, `attendance_status` | Explicit grade and attendance status when available. Grades are recorded as printed. |
| `source_id`, `source_locator`, `source_type`, `posted_at_local`, `source_note` | Trace the score to `sources.csv` and then to its page, image entry, or spreadsheet row. PDF text lines are one-based. Post times are local WhatsApp export times in Asia/Kolkata. |

Names, raw enrollment numbers and phone numbers are omitted. Use `student_id` for grouped validation or joins, and keep it out of predictors.

Two roll numbers in the math photo have conflicting handwritten scores, so their values are null. Crossed-out entries are omitted. Omitted WhatsApp media cannot be recovered from the exports. Two register photos contain intermediate figures without a confirmed course or reliable column labels, so they are listed as unresolved in the source index.

## Load numeric marks

```python
import pandas as pd

marks = pd.read_parquet("marks.parquet")
numeric_marks = marks.loc[marks["unit"].eq("points") & marks["score"].notna()].copy()
```

For a model that predicts endterm marks, select `component == "endterm"` as the target. Use input fields available before the exam. Course totals and related post-exam grades contain information about the target.
