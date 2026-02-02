# Load model directly
from transformers import AutoTokenizer, AutoModelForCausalLM
from rich.console import Console
from rich.panel import Panel
from rich.markdown import Markdown
from rich.table import Table
from rich.prompt import Prompt

console = Console()

console.print(Panel.fit("🤖 [bold cyan]FunctionGemma Interactive Chat[/bold cyan]", border_style="cyan"))

with console.status("[bold green]Loading tokenizer...", spinner="dots"):
    tokenizer = AutoTokenizer.from_pretrained("google/functiongemma-270m-it")
console.print("✓ [green]Tokenizer loaded successfully[/green]")

with console.status("[bold green]Loading model...", spinner="dots"):
    model = AutoModelForCausalLM.from_pretrained("google/functiongemma-270m-it")
console.print("✓ [green]Model loaded successfully[/green]")

console.print("\n[bold cyan]Chat started! Type 'exit' or 'quit' to end the conversation.[/bold cyan]\n")

while True:
    user_input = Prompt.ask("\n[bold yellow]You[/bold yellow]")
    
    if user_input.lower() in ['exit', 'quit']:
        console.print("\n[bold cyan]Goodbye! 👋[/bold cyan]")
        break
    
    messages = [{"role": "user", "content": user_input}]
    
    with console.status("[bold green]Generating response...", spinner="dots"):
        inputs = tokenizer.apply_chat_template(
            messages,
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
            temperature=0,
        ).to(model.device)
        
        outputs = model.generate(**inputs, max_new_tokens=200)
    
    response = tokenizer.decode(outputs[0][inputs["input_ids"].shape[-1]:], skip_special_tokens=True)
# Load model directly
    console.print("\n[bold green]Assistant:[/bold green]")
    console.print(Panel(response, border_style="green", title="Model Output"))
