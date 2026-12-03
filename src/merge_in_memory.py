# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import difflib


def diff_make(text1, text2):
    """Returns the unified diff for two strings."""
    text1_lines = manual_splitlines(text1)
    text2_lines = manual_splitlines(text2)
    _unused_differ = difflib.Differ()
    diff = difflib.unified_diff(text1_lines, text2_lines, lineterm="")

    return diff_to_string(diff)


def manual_splitlines(text):
    """Since str.splitlines() removes \\r's from the text as well as \\n's
    (in one fell swoop), use a manual method to split up the lines.
    NOTE: If lines are split with something other than \\n, this method
    will not function properly!
    """
    return text.split("\n")


def diff_to_string(diff):
    """Simply takes a generator diff (eg. from difflib) and outputs it as a string."""
    output = "\n".join(list(diff))
    return output


def diff_apply(text, diff_text, reverse=False):
    """Apply a single-file diff, retaining compatibility with unmarked EOFs.

    Explicit no-newline markers describe the old/new file's final LF. Legacy
    patches without those markers retain the existing newline convention.
    """
    diff_lines = manual_splitlines(diff_text)
    text_lines = manual_splitlines(text)
    text_patched = text_lines

    # Iterate through diff sections
    i = 0
    old_remaining = new_remaining = 0
    previous_record = None
    old_no_newline = new_no_newline = False
    has_eof_marker = False

    for line in diff_lines:
        i += 1

        if line.startswith("@"):
            old_info, new_info = get_info_from_diff_info_line(line)
            old_remaining = int(old_info[1]) if len(old_info) > 1 else 1
            new_remaining = int(new_info[1]) if len(new_info) > 1 else 1
            destination = old_info if reverse else new_info
            count = old_remaining if reverse else new_remaining
            # Empty ranges name the boundary after a line, including line 0.
            # Nonempty ranges name their first line using one-based indexing.
            i = int(destination[0]) - (1 if count else 0)
            previous_record = None

        elif not (old_remaining or new_remaining) and (
            line.startswith("---") or line.startswith("+++")
        ):
            previous_record = None

        elif line.startswith("\\"):
            i -= 1  # Meta-line (e.g. "\ No newline at end of file"); undo unconditional i += 1
            if line == "\\ No newline at end of file" and previous_record in (
                "-",
                "+",
                " ",
            ):
                has_eof_marker = True
                old_no_newline |= previous_record in ("-", " ")
                new_no_newline |= previous_record in ("+", " ")

        elif line.startswith("-"):
            old_remaining -= 1
            previous_record = "-"

            if not reverse:
                # Delete the line.
                if i > 0 and i - 1 < len(text_patched):
                    del text_patched[i - 1]
                    i -= 1
                else:
                    print(
                        f"Warning: Cannot delete line at index {i - 1}, out of range (max: {len(text_patched) - 1})"
                    )
            else:
                # Add in a new line.
                line = line[1:]
                if i > 0 and i - 1 <= len(text_patched):
                    text_patched.insert(i - 1, line)
                else:
                    print(
                        f"Warning: Cannot insert line at index {i - 1}, out of range (max: {len(text_patched)})"
                    )

        elif line.startswith("+"):
            new_remaining -= 1
            previous_record = "+"

            if not reverse:
                # Add in a new line.
                line = line[1:]
                if i > 0 and i - 1 <= len(text_patched):
                    text_patched.insert(i - 1, line)
                else:
                    print(
                        f"Warning: Cannot insert line at index {i - 1}, out of range (max: {len(text_patched)})"
                    )
            else:
                # Delete the line.
                if i > 0 and i - 1 < len(text_patched):
                    del text_patched[i - 1]
                    i -= 1
                else:
                    print(
                        f"Warning: Cannot delete line at index {i - 1}, out of range (max: {len(text_patched) - 1})"
                    )

        elif line.startswith(" "):
            old_remaining -= 1
            new_remaining -= 1
            previous_record = " "

    has_output_lines = bool(text_patched)
    text_patched = "\n".join(text_patched)
    if has_eof_marker:
        destination_no_newline = old_no_newline if reverse else new_no_newline
        # split('\n') leaves a sentinel for a terminated (or empty) source.
        # Adjust exactly that LF; never strip actual blank lines or CR bytes.
        source_has_sentinel = not text or text.endswith("\n")
        if (
            destination_no_newline
            and source_has_sentinel
            and text_patched.endswith("\n")
        ):
            text_patched = text_patched[:-1]
        elif (
            not destination_no_newline and not source_has_sentinel and has_output_lines
        ):
            text_patched += "\n"
    return text_patched


def diff_apply_bulk(text, diff_list, reverse=False):
    """Apply a number of diffs in order. Do this naively initially."""
    if reverse:
        diff_list = diff_list[::-1]
    for diff in diff_list:
        text = diff_apply(text, diff, reverse)
    return text


def get_info_from_diff_info_line(line):
    """Returns the information from a line if it it is a line that provides line info.
    NOTE: This function falls apart if called on any other type of line.
    """
    line = line.replace("-", "")
    line = line.replace("+", "")
    line = line.strip("@")
    line = line.strip()
    line = line.split(" @")

    # Detect ndiff
    _unused_ndiff = len(line)
    line = line[0]

    # print line
    old_info, new_info = line.split(" ")
    old_info = old_info.split(",")
    new_info = new_info.split(",")
    # print line
    return old_info, new_info
