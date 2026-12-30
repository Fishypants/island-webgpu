# ---------------------------------------------------------------------------
# Minimal local web server for the Island project (no Python or other installs needed).
# Serves the folder this script lives in at http://localhost:<Port>/ and opens the
# browser. Browsers block JavaScript modules and shader files on pages opened straight
# from disk, which is why the project has to be served.
#
# Only this computer can reach it. Files are sent with caching disabled, so edits
# show up on a normal reload. Stop it with Ctrl+C or by closing the window.
#
# Two small extras for the editors (local only):
#	GET  /api/list?type=materials                          -> JSON list of the .json files in assets/materials
#	POST /api/save?type=materials&name=sand.json[&overwrite=1]  (body = the JSON to save)
#	     writes assets/materials/sand.json (409 if it exists and overwrite is not set),
#	     then rewrites assets/materials/index.json, the list used when there is no server.
# Only .json files directly inside assets/<type>/ can be written.
#
# Usage:
#	powershell -NoProfile -ExecutionPolicy Bypass -File serve.ps1 -Port 8000
#	(start_server.bat does this for you)
# ---------------------------------------------------------------------------

param( [int]$Port = 8000 )

$root = [System.IO.Path]::GetFullPath( ( Split-Path -Parent $MyInvocation.MyCommand.Path ) )

# content types by file extension (JavaScript modules must be served as JavaScript)
$mime_types = @{
	'.html' = 'text/html; charset=utf-8'
	'.js' = 'text/javascript; charset=utf-8'
	'.mjs' = 'text/javascript; charset=utf-8'
	'.css' = 'text/css; charset=utf-8'
	'.json' = 'application/json; charset=utf-8'
	'.wgsl' = 'text/plain; charset=utf-8'
	'.md' = 'text/plain; charset=utf-8'
	'.txt' = 'text/plain; charset=utf-8'
	'.png' = 'image/png'
	'.jpg' = 'image/jpeg'
	'.jpeg' = 'image/jpeg'
	'.svg' = 'image/svg+xml'
	'.ico' = 'image/x-icon'
	'.bin' = 'application/octet-stream'
}

# Sends a short JSON reply.
function Send-Json( $response, [int]$status, [string]$json ) {
	$bytes = [System.Text.Encoding]::UTF8.GetBytes( $json )
	$response.StatusCode = $status
	$response.ContentType = 'application/json; charset=utf-8'
	$response.Headers.Add( 'Cache-Control', 'no-cache' )
	$response.ContentLength64 = $bytes.Length
	$response.OutputStream.Write( $bytes, 0, $bytes.Length )
}

# The .json file names in an asset folder (index.json itself excluded), sorted.
function Get-AssetList( [string]$folder ) {
	if ( -not ( Test-Path -LiteralPath $folder -PathType Container ) ) {
		return @()
	}
	return @( Get-ChildItem -LiteralPath $folder -Filter '*.json' -File | Where-Object { $_.Name -ne 'index.json' } | Sort-Object Name | ForEach-Object { $_.Name } )
}

# Handles /api/list and /api/save. Asset type and file name are checked so only
# assets/<type>/<name>.json can ever be touched.
function Invoke-AssetApi( $request, $response, [string]$url_path ) {
	$type = $request.QueryString[ 'type' ]
	if ( -not $type -or $type -notmatch '^[a-z_]+$' ) {
		Send-Json $response 400 '{"error":"bad asset type"}'
		return
	}
	$folder = Join-Path ( Join-Path $root 'assets' ) $type

	if ( $url_path -eq '/api/list' ) {
		$names = Get-AssetList $folder
		Send-Json $response 200 ( ConvertTo-Json -InputObject @( $names ) -Compress )
		return
	}

	if ( $url_path -eq '/api/save' -and $request.HttpMethod -eq 'POST' ) {
		$name = $request.QueryString[ 'name' ]
		if ( -not $name -or $name -notmatch '^[a-z0-9_]+\.json$' -or $name -eq 'index.json' ) {
			Send-Json $response 400 '{"error":"bad file name"}'
			return
		}
		$file_path = Join-Path $folder $name
		if ( ( Test-Path -LiteralPath $file_path ) -and $request.QueryString[ 'overwrite' ] -ne '1' ) {
			Send-Json $response 409 '{"error":"exists"}'
			return
		}
		# read and check the body (must be valid JSON, under 20 MB)
		if ( $request.ContentLength64 -gt 20MB ) {
			Send-Json $response 413 '{"error":"too large"}'
			return
		}
		$reader = New-Object System.IO.StreamReader( $request.InputStream, [System.Text.Encoding]::UTF8 )
		$text = $reader.ReadToEnd()
		$reader.Close()
		try {
			$null = ConvertFrom-Json $text
		} catch {
			Send-Json $response 400 '{"error":"not valid JSON"}'
			return
		}
		# write the file (UTF-8 without a byte order mark), then refresh index.json
		if ( -not ( Test-Path -LiteralPath $folder ) ) {
			$null = New-Item -ItemType Directory -Path $folder
		}
		$utf8 = New-Object System.Text.UTF8Encoding( $false )
		[System.IO.File]::WriteAllText( $file_path, $text, $utf8 )
		$names = Get-AssetList $folder
		[System.IO.File]::WriteAllText( ( Join-Path $folder 'index.json' ), ( ConvertTo-Json -InputObject @( $names ) ), $utf8 )
		Write-Host "SAVED assets/$type/$name"
		Send-Json $response 200 '{"saved":true}'
		return
	}

	Send-Json $response 404 '{"error":"unknown api call"}'
}

# start listening
$listener = New-Object System.Net.HttpListener
$listener.Prefixes.Add( "http://localhost:$Port/" )
try {
	$listener.Start()
} catch {
	Write-Host "Could not start the server on port $Port. Is another server already running?"
	Write-Host $_.Exception.Message
	exit 1
}

Write-Host "Serving $root"
Write-Host "Island:           http://localhost:$Port/"
Write-Host "Material Editor:  http://localhost:$Port/editors/material/"
Write-Host "Plant Editor:     http://localhost:$Port/editors/plant/"
Write-Host "Rock Editor:      http://localhost:$Port/editors/rock/"
Write-Host ''
Write-Host 'Press Ctrl+C or close this window to stop the server.'
Write-Host ''
Start-Process "http://localhost:$Port/"

try {
	while ( $listener.IsListening ) {
		# wait for a request in short steps, so Ctrl+C can still stop the script
		$pending = $listener.GetContextAsync()
		while ( -not $pending.AsyncWaitHandle.WaitOne( 200 ) ) { }
		$context = $pending.GetAwaiter().GetResult()
		$request = $context.Request
		$response = $context.Response
		try {
			$url_path = [System.Uri]::UnescapeDataString( $request.Url.AbsolutePath )

			# editor extras: list and save assets
			if ( $url_path.StartsWith( '/api/' ) ) {
				Invoke-AssetApi $request $response $url_path
				continue
			}

			# map the URL path to a file inside the project folder
			$relative = $url_path.TrimStart( '/' ).Replace( '/', '\' )
			$file_path = [System.IO.Path]::GetFullPath( ( Join-Path $root $relative ) )
			$inside_root = $file_path.StartsWith( $root, [System.StringComparison]::OrdinalIgnoreCase )

			# folders: redirect to a trailing slash, then serve their index.html
			if ( $inside_root -and ( Test-Path -LiteralPath $file_path -PathType Container ) ) {
				if ( -not $url_path.EndsWith( '/' ) ) {
					$response.StatusCode = 301
					$response.RedirectLocation = $url_path + '/'
					continue
				}
				$file_path = Join-Path $file_path 'index.html'
			}

			if ( $inside_root -and ( Test-Path -LiteralPath $file_path -PathType Leaf ) ) {
				$bytes = [System.IO.File]::ReadAllBytes( $file_path )
				$extension = [System.IO.Path]::GetExtension( $file_path ).ToLower()
				$content_type = $mime_types[ $extension ]
				if ( -not $content_type ) {
					$content_type = 'application/octet-stream'
				}
				$response.ContentType = $content_type
				$response.Headers.Add( 'Cache-Control', 'no-cache' )
				$response.ContentLength64 = $bytes.Length
				$response.OutputStream.Write( $bytes, 0, $bytes.Length )
				Write-Host "200  $url_path"
			} else {
				$response.StatusCode = 404
				$message = [System.Text.Encoding]::UTF8.GetBytes( "Not found: $url_path" )
				$response.OutputStream.Write( $message, 0, $message.Length )
				Write-Host "404  $url_path"
			}
		} catch {
			Write-Host "Error serving $( $request.Url ): $( $_.Exception.Message )"
		} finally {
			$response.Close()
		}
	}
} finally {
	$listener.Stop()
	$listener.Close()
}
