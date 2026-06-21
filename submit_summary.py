import sys
from databricks.sdk import WorkspaceClient
from databricks.sdk.service import jobs
w = WorkspaceClient(profile='End to End Recommender')
resp = w.jobs.submit(run_name='summary-v2', tasks=[jobs.SubmitTask(task_key='sum', notebook_task=jobs.NotebookTask(notebook_path='/Workspace/Users/shudulesley@gmail.com/end_to_end_recommender/src/_summary.py'))])
sys.stdout.write(str(resp.run_id))
