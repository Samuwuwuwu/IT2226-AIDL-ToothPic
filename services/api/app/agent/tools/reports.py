from .contracts import Evidence, PatientContext, Tool, ToolInput, ToolResult


class ReportInput(ToolInput):
    pass


def report_tool() -> Tool:
    async def report_findings(_: ReportInput, context: PatientContext) -> ToolResult:
        if not context.report:
            return ToolResult(status="unavailable", data={"reason": "No report is attached."})
        report = context.report
        return ToolResult(status="ok", evidence=[
            Evidence(id=f"report-{report.id}:{index + 1}", kind="report", source="Attached report",
                     section=finding.section, text=finding.text, page=finding.page)
            for index, finding in enumerate(report.findings)
        ])

    return Tool("get_report_findings",
             "Read page-numbered findings in the active uploaded PDF. Takes no arguments. "
             "Use for the user's actual findings or before explaining their report.",
             ReportInput, report_findings)
