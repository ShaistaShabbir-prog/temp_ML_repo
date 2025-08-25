import typer

app = typer.Typer(help='Template ML Repo CLI')

@app.command()
def hello(name: str = 'world'):
    print(f'Hello {name}')

if __name__ == '__main__':
    app()