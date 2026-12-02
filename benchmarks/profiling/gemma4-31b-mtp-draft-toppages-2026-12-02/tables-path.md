| arm | request | cycles off / arm | T_path (tokens before the paths split) | T_text (shared leading tokens) | verdict |
|---|---|---|---|---|---|
| on256 | bench #2 | 78 / 83 | 5 | 115 | path sensitivity |
| on256 | bench #3 | 82 / 79 | 59 | 151 | path sensitivity |
| on256b | bench #2 | 78 / 83 | 5 | 115 | path sensitivity |
| on256b | bench #3 | 82 / 79 | 59 | 151 | path sensitivity |
| on64 | bench #2 | 78 / 80 | 5 | 135 | path sensitivity |
| on64 | bench #3 | 82 / 81 | 46 | 151 | path sensitivity |
| on512 | bench #2 | 78 / 82 | 5 | 115 | path sensitivity |
| on512 | bench #3 | 82 / 77 | 46 | 151 | path sensitivity |
| on256r5 | bench #2 | 78 / 83 | 5 | 115 | path sensitivity |
| on256r5 | bench #3 | 82 / 84 | 46 | 151 | path sensitivity |
| on64min0 | mid #1 | 45 / 45 | 48 | 90 | path sensitivity |
| on64min0 | mid #3 | 45 / 42 | 32 | 43 | path sensitivity |
| on64min0 | mid #7 | 39 / 41 | 19 | 50 | path sensitivity |

on256 {'requests': 20, 'same_text': 18, 'same_text_same_path': 18, 'differs_after_path_split': 2, 'unexplained': 0}
on256b {'requests': 20, 'same_text': 18, 'same_text_same_path': 18, 'differs_after_path_split': 2, 'unexplained': 0}
on64 {'requests': 20, 'same_text': 18, 'same_text_same_path': 18, 'differs_after_path_split': 2, 'unexplained': 0}
on512 {'requests': 20, 'same_text': 18, 'same_text_same_path': 18, 'differs_after_path_split': 2, 'unexplained': 0}
on256r5 {'requests': 20, 'same_text': 18, 'same_text_same_path': 18, 'differs_after_path_split': 2, 'unexplained': 0}
on64min0 {'requests': 18, 'same_text': 15, 'same_text_same_path': 10, 'differs_after_path_split': 3, 'unexplained': 0}
on256dense {'requests': 20, 'same_text': 20, 'same_text_same_path': 20, 'differs_after_path_split': 0, 'unexplained': 0}
off2 {'requests': 20, 'same_text': 20, 'same_text_same_path': 20, 'differs_after_path_split': 0, 'unexplained': 0}
pristine {'requests': 20, 'same_text': 20, 'same_text_same_path': 20, 'differs_after_path_split': 0, 'unexplained': 0}
