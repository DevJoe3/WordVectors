# WordVectors
A shared repository for the development of a Transformer model from first principles

# Authentication via CLI
In 2021, github altered CLI security requirements. Historically, a user could access repositories
via a CLI by account password authentication. This is no longer possible.

Now, a 'Personal Access Token' must be used. To generate a PAT:
1) In a browser, open a github.com page and sign in.
2) In the upper right-hand corner, click your profile icon.
3) Select settings.
4) Select Developer Settings.
5) Select Personal Access Tokens
6) On this page, create and access token.

To use the access token, execute git commands to github as usual. When asked for a password, enter
the PAT and not your regular account password.
