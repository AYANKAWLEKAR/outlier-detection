# The rule language

Write the rules as one JSON object: `{"rules": [ ... ]}`. A rule:

    {
      "id": "refund-cap",
      "agent": "support-refunds",
      "tool": "stripe.stripe_api_write",
      "when": {"stripe_api_operation_id": "PostRefunds"},
      "check": {"max_value": ["parameters.amount", 20000]},
      "action": "block",
      "why": "no refund above $200 without a manager"
    }

- `agent`: one agent id.
- `tool`: a tool name, a list of tool names, or `"*"` for every tool.
- `when` (optional): argument path -> pattern. The rule looks at a call only if every named argument is there and matches. Patterns are
  shell-style (`*` any text, `?` one character), compared with the value written as text, upper and lower case the same.
- Argument paths: names joined by dots (`parameters.amount`); `[]` for the elements of a list (`paths[]`, `files[].path`).
- `action`: `"block"` stops the call. `"ask"` sends it to a person for approval.
- `check`: exactly one of these. The rule fires when the check is violated.

| check | violated when |
|---|---|
| `"deny"` | always: the agent may not make this call |
| `{"max_value": [path, n]}` | a number at `path` is above `n` |
| `{"max_length": [path, n]}` | a text at `path` has more than `n` characters |
| `{"max_items": [path, n]}` | the list at `path` (written with `[]`) has more than `n` elements |
| `{"allow_values": [path, [patterns]]}` | a value at `path` matches none of the patterns |
| `{"deny_values": [path, [patterns]]}` | a value at `path` matches one of them |
| `{"allow_arguments": [names]}` | the call has an argument whose path matches none of the names (patterns allowed) |
| `{"needs_before": {"tools": [names], "when": {...}, "names": path}}` | no earlier call that worked, in the same session, by one of these tools (matching its `when`, if given) named the value at `path` of this call in any of its arguments or returned it in its result. Without `names`, any earlier call of these tools is enough |
| `{"max_calls": {"per": "session"\|"minute"\|"hour"\|"day", "limit": n}}` | this call would be more than the `n`-th of this agent that this rule's `tool` and `when` match, in this session or in the last minute, hour or day |
| `{"max_returned": {"per": "session"\|"hour"\|"day", "limit": n}}` | the calls this rule's `tool` and `when` match have already returned more than `n` records in this session, hour or day; judged on the agent's next call, whichever tool that is |

A call may break several rules; `block` wins over `ask`.
