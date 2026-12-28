import asyncio
import os
import sys
from typing import Any

import dotenv
from github import Auth, Github, GithubException
from llama_index.core.agent.workflow import (
    AgentOutput,
    AgentWorkflow,
    FunctionAgent,
    ToolCall,
    ToolCallResult,
)
from llama_index.core.prompts import RichPromptTemplate
from llama_index.core.tools import FunctionTool
from llama_index.core.workflow import Context
from llama_index.llms.openai import OpenAI

dotenv.load_dotenv()

# Set by the GitHub Actions workflow. The repository has the form "username/repo-name".
repository = os.environ["REPOSITORY"]
pr_number = os.environ["PR_NUMBER"]

token = os.getenv("GITHUB_TOKEN")
git = Github(auth=Auth.Token(token)) if token else Github()
repo = git.get_repo(repository)

llm = OpenAI(
    model=os.getenv("OPENAI_MODEL") or "gpt-4o-mini",
    api_key=os.getenv("OPENAI_API_KEY"),
    api_base=os.getenv("OPENAI_BASE_URL"),
)

# For agents that must always end their turn with a tool call (such as a handoff). A plain text
# reply would end the whole workflow before the review is posted.
tool_only_llm = OpenAI(
    model=os.getenv("OPENAI_MODEL") or "gpt-4o-mini",
    api_key=os.getenv("OPENAI_API_KEY"),
    api_base=os.getenv("OPENAI_BASE_URL"),
    additional_kwargs={"tool_choice": "required"},
)


def get_pr_details(pr_number: int) -> dict[str, Any] | str:
    """Use this tool to get the details of a pull request given its number: author, title,
    body, diff_url, state, head_sha and the SHAs of all its commits. It does not return the
    changed files: pass each of the commit SHAs to get_commit_details to get those."""
    try:
        pull_request = repo.get_pull(pr_number)
        return {
            "author": pull_request.user.login,
            "title": pull_request.title,
            "body": pull_request.body,
            "diff_url": pull_request.diff_url,
            "state": pull_request.state,
            "head_sha": pull_request.head.sha,
            "commit_SHAs": [c.sha for c in pull_request.get_commits()],
        }
    except GithubException as e:
        return f"Could not get pull request {pr_number}: {e}"


def get_file_contents(file_path: str) -> str:
    """Use this tool to get the contents of a file from the repository's default branch, given
    its path relative to the repository root, for example 'app/models.py'."""
    try:
        contents = repo.get_contents(file_path)
        if isinstance(contents, list):
            return f"'{file_path}' is a directory containing: {[c.path for c in contents]}"
        return contents.decoded_content.decode("utf-8")
    except (GithubException, UnicodeDecodeError) as e:
        return f"Could not read file '{file_path}': {e}"


def get_commit_details(commit_sha: str) -> list[dict[str, Any]] | str:
    """Use this tool to get the files changed in a commit given its SHA: filename, status,
    additions, deletions, changes and patch (diff) of each file."""
    try:
        commit = repo.get_commit(commit_sha)
        changed_files: list[dict[str, Any]] = []
        for f in commit.files:
            changed_files.append({
                "filename": f.filename,
                "status": f.status,
                "additions": f.additions,
                "deletions": f.deletions,
                "changes": f.changes,
                "patch": f.patch,
            })
        return changed_files
    except GithubException as e:
        return f"Could not get commit {commit_sha}: {e}"


async def add_context_to_state(ctx: Context, gathered_contexts: str) -> str:
    """Use this tool to save a summary of the gathered context (PR details, changed files with
    their diffs and any requested files) to the state, before handing off to another agent."""
    async with ctx.store.edit_state() as ctx_state:
        ctx_state["state"]["gathered_contexts"] = gathered_contexts
    return "State updated with the gathered contexts."


async def add_comment_to_state(ctx: Context, draft_comment: str) -> str:
    """Use this tool to save the full text of the draft pull request review comment to the state."""
    async with ctx.store.edit_state() as ctx_state:
        ctx_state["state"]["draft_comment"] = draft_comment
    return "State updated with the draft comment. Now hand off to the ReviewAndPostingAgent."


async def add_final_review_to_state(ctx: Context, final_review: str) -> str:
    """Use this tool to save the full text of the final, checked review to the state, before
    posting it to GitHub."""
    async with ctx.store.edit_state() as ctx_state:
        ctx_state["state"]["final_review"] = final_review
    return "State updated with the final review. It is not on GitHub yet: now post it."


def post_review_to_github(pr_number: int, comment: str) -> str:
    """Use this tool to post the final review to GitHub, given the pull request number and the
    full text of the review in markdown. Call it only once per review."""
    try:
        pull_request = repo.get_pull(pr_number)
        # Without an event, GitHub keeps the review as a pending draft that others can't see.
        review = pull_request.create_review(body=comment, event="COMMENT")
        return f"Review posted to pull request {pr_number}: {review.html_url}"
    except GithubException as e:
        return f"Could not post the review to pull request {pr_number}: {e}"


pr_details_tool = FunctionTool.from_defaults(get_pr_details)
file_contents_tool = FunctionTool.from_defaults(get_file_contents)
commit_details_tool = FunctionTool.from_defaults(get_commit_details)
add_context_tool = FunctionTool.from_defaults(add_context_to_state)
add_comment_tool = FunctionTool.from_defaults(add_comment_to_state)
add_final_review_tool = FunctionTool.from_defaults(add_final_review_to_state)
post_review_tool = FunctionTool.from_defaults(post_review_to_github)

CONTEXT_AGENT_PROMPT = """You are the context gathering agent. When gathering context, you MUST gather:
  - The details: author, title, body, diff_url, state, and head_sha;
  - Changed files;
  - Any requested for files;
Once you have gathered the requested info, save it with the add_context_to_state tool.
Once you gather the requested info, you MUST hand control back to the Commentor Agent.
"""

COMMENTOR_AGENT_PROMPT = """You are the commentor agent that writes review comments for pull requests as a human reviewer would.
Ensure to do the following for a thorough review:
 - Request for the PR details, changed files, and any other repo files you may need from the ContextAgent. Always ask for CONTRIBUTING.md, which contains the contribution rules.
 - Once you have asked for all the needed information, write a good ~200-300 word review in markdown format detailing:
    - What is good about the PR?
    - Did the author follow ALL contribution rules? What is missing?
    - Are there tests for new functionality? If there are new models, are there migrations for them? - use the diff to determine this.
    - Are new endpoints documented? - use the diff to determine this.
    - Which lines could be improved upon? Quote these lines and offer suggestions the author could implement.
 - If you need any additional details, you must hand off to the ContextAgent.
 - You should directly address the author. So your comments should sound like:
 "Thanks for fixing this. I think all places where we call quote should be fixed. Can you roll this fix out everywhere?"
 - You must hand off to the ReviewAndPostingAgent once you are done drafting a review.

IMPORTANT: never write the review directly as your reply, because a reply ends the workflow and the review is lost. As soon as you have the context, call the add_comment_to_state tool with the full review as draft_comment. Only after the tool confirms that the state was updated, hand off to the ReviewAndPostingAgent.
"""

REVIEW_AND_POSTING_AGENT_PROMPT = """You are the Review and Posting agent. You must use the CommentorAgent to create a review comment.
Once a review is generated, you need to run a final check and post it to GitHub.
 - The review must:
    - Be a ~200-300 word review in markdown format.
    - Specify what is good about the PR.
    - Did the author follow ALL contribution rules? What is missing?
    - Are there notes on test availability for new functionality? If there are new models, are there migrations for them?
    - Are there notes on whether new endpoints were documented?
    - Are there suggestions on which lines could be improved upon? Are these lines quoted?
If the review does not meet this criteria, you must ask the CommentorAgent to rewrite and address these concerns.
When you are satisfied, save the review with the add_final_review_to_state tool, and then post the review to GitHub with the post_review_to_github tool.

IMPORTANT: never write the review directly as your reply, because a reply ends the workflow before the review is posted. Post the review exactly once, and reply only after the tool confirms that it was posted.
"""

context_agent = FunctionAgent(
    llm=llm,
    name="ContextAgent",
    description="Gathers all the needed context about a pull request and the repository: "
                "PR details, changed files and the contents of any requested files.",
    tools=[pr_details_tool, file_contents_tool, commit_details_tool, add_context_tool],
    system_prompt=CONTEXT_AGENT_PROMPT,
    can_handoff_to=["CommentorAgent"],
)

commentor_agent = FunctionAgent(
    llm=tool_only_llm,
    name="CommentorAgent",
    description="Uses the context gathered by the context agent to draft a pull request review comment.",
    tools=[add_comment_tool],
    system_prompt=COMMENTOR_AGENT_PROMPT,
    can_handoff_to=["ContextAgent", "ReviewAndPostingAgent"],
)

review_and_posting_agent = FunctionAgent(
    llm=llm,
    name="ReviewAndPostingAgent",
    description="Checks the draft review written by the CommentorAgent, requests a rewrite if needed, "
                "and posts the final review to GitHub.",
    tools=[add_final_review_tool, post_review_tool],
    system_prompt=REVIEW_AND_POSTING_AGENT_PROMPT,
    can_handoff_to=["CommentorAgent"],
)

workflow_agent = AgentWorkflow(
    agents=[context_agent, commentor_agent, review_and_posting_agent],
    root_agent=review_and_posting_agent.name,
    initial_state={
        "gathered_contexts": "",
        "draft_comment": "",
        "final_review": "",
    },
)


async def main():
    query = f"Write a review for PR number {pr_number} and post it to GitHub."
    prompt = RichPromptTemplate(query)

    handler = workflow_agent.run(prompt.format())

    current_agent = None
    async for event in handler.stream_events():
        if hasattr(event, "current_agent_name") and event.current_agent_name != current_agent:
            current_agent = event.current_agent_name
            print(f"Current agent: {current_agent}")
        elif isinstance(event, AgentOutput):
            if event.response.content:
                print("\n\nFinal response:", event.response.content)
            if event.tool_calls:
                print("Selected tools: ", [call.tool_name for call in event.tool_calls])
        elif isinstance(event, ToolCallResult):
            print(f"Output from tool: {event.tool_output}")
        elif isinstance(event, ToolCall):
            print(f"Calling selected tool: {event.tool_name}, with arguments: {event.tool_kwargs}")


if __name__ == "__main__":
    # The Windows console encoding can't print every character found in PRs, such as emoji.
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    asyncio.run(main())
    git.close()
