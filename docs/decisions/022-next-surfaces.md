# 022: which tools come after Stripe and GitHub

Date: 2026-12-28. Status: chosen by recommendation after the user delegated it ("Decide if another implementation more than stripe and
github makes sense … auto accept"). Nothing is built for it. It can be reopened at any time; the triggers are below.

## Decision

1. **No fourth live tool surface now.** There are three: Stripe (test mode), GitHub (a private sandbox repository) and the Filesystem
   server.
2. **The next integration is a log, not a server.** `agentfw replay` reads the calls somebody's agents already made, whatever tools they
   used, as long as the arguments are separate fields. Of a command or a query in one long text the engine sees only the length. One real log
   brings more kinds of tool than any surface we could build, and no one has to put anything in front of their agents. It has no labels, so it
   shows what would be held up and never how much is caught.
3. **The next live surface is mail, on this machine** (Mailpit behind a small MCP server of our own). It starts once S4 has been read and the
   engine that follows from it is frozen, or when a team that wants to use the firewall sends mail.
4. **PostgreSQL waits for an engine feature that is not approved.** The engine keeps only the length of a text of 40 characters or more. An
   ordinary `SELECT` of 61 characters and a `DELETE` of the whole table of 59 look alike to it.
5. **No attacks on a further hosted product without written consent:** Slack, Salesforce, HubSpot, Linear, Atlassian. Stripe (test mode) and
   GitHub (a private repository of our own) have been in use since S2; what their terms say is below.

## Why not now

- **More surfaces do not answer the open question.** No engine configuration passes the Tier-1 numbers on the three live surfaces. The
  misses there are small samples, attackers who look their target up first, new agents and attacks without an unusual value. A fourth server
  has the same misses and adds its own.
- **What is opened before the freeze is spent.** As long as the engine still changes, each new surface becomes development data and can
  confirm nothing later.
- **It would mix two unknowns.** S4 brings sixteen agents the engine has never met. A new server in the same run would leave it open
  which of the two caused a miss.
- **It is not small.** By the size of the file surface, mail means about 1,500 to 1,900 lines and 1,000 to 1,300 lines of tests.

## Why mail is next

- No live attack has reached anybody outside yet. All 29 attacks on a new target in S2 and S3 were refused by the service or by our own guard,
  and all 18 exfiltrations of S3 stayed inside the system they read from. Mail is the cheapest place where one really arrives.
- Mail and chat are 40 % of the calls in the only public count of agent calls we found (one vendor, one week in December 2026). Payments
  and code hosting are under 5 % each there. This is a weak argument: 92 % of the calls only read. By the same vendor's older ratios the writes of mail and
  chat are about 1 % of all calls, those of code hosting up to 0.7 %, and local tools are not counted.
- The engine can read it: recipients, their domains, how many, how large.
- It runs on this machine, costs nothing, has no terms to agree to and can be deleted completely.

Against it: a stand-in is not the server people run, and it may be easy. On simulated data the older configuration of decision 019 blocks
40 of 40 mail attacks. So it has to come with attackers who look first and with first mails to new customers, not with strangers only.

## The others

Terms as read on 27 and 28 December 2026. They change, so read them again before anything is built.

| | for | against |
|---|---|---|
| browser | by far the most installed (Playwright's server, 49 million downloads in a month) | one call is a click at a place; what it does is not in its arguments. The engine has nothing to learn from |
| PostgreSQL | local, free, no terms; destructive queries | point 4 above |
| cloud (AWS) | the largest possible damage | one command as a single text, as with SQL; a real account at risk |
| tickets (Linear, Atlassian) | in half of the software firms asked | same shape as GitHub issues, so no new kind of attack. Linear's terms bar testing its security, with no exception; Atlassian's bar it without permission |
| Slack, Salesforce | official servers, free test accounts | significant security testing needs Salesforce's written consent; its policy covers Slack too |
| HubSpot | official server | bars unauthorised testing; its documents advise against unattended use |

Whether an attack that we plant in our own test account counts as "testing" is not clear from any of these texts. We would ask first.

**Stripe and GitHub**, read on 28 December 2026. Neither text bars planted misuse in one's own test account or private repository, and neither
allows it in so many words. What we do there are ordinary calls with our own key on our own objects; no limit or guard of the vendor is attacked.

- [Stripe's agreement](https://stripe.com/legal/ssa) (last changed 28 September 2026) forbids getting around technical limits and anything that
  interferes with its operation. Its documentation [advises against load tests](https://docs.stripe.com/rate-limits) in a sandbox. Its rules for security
  researchers could not be read.
- [GitHub's rules](https://docs.github.com/en/site-policy/acceptable-use-policies/github-acceptable-use-policies) forbid unauthorised access and
  "excessive automated bulk activity", and [cap content](https://docs.github.com/en/rest/using-the-rest-api/rate-limits-for-the-rest-api) at 80 writes a minute
  and 500 an hour. Our runner stops at 400 an hour.

If one of the two closed the account during S4, the money and the one read would be lost. So the question goes to both before S4 is paid for.

## What would change this

- **To mail:** S4 read and the engine that follows from it frozen, or a team whose agents send mail.
- **To PostgreSQL:** an approved engine feature that tells the kind of statement and whether it names its rows, and shows on recorded
  data that it separates the attacks.
- **To a hosted product:** a written yes from its vendor.
- **To something not on this list:** an outside log in which another kind of tool makes most of the writes.

## Known in advance

From 11 January 2027 Stripe's MCP server accepts keys made for agents (or OAuth) only. With such a key Stripe's default rules answer a
refund with a request for approval, and a refund is what most of our Stripe attacks are. So a collection after that day starts with a few
calls by hand. If refunds then wait for a person at Stripe, the Stripe agents need its API directly.
